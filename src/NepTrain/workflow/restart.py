"""Archive a workflow rewind and replay its filesystem changes after interruption."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from uuid import uuid4

from NepTrain.config.diff import config_with_content_hashes
from NepTrain.config.loader import load_project_config
from NepTrain.runtime.content_addressing import canonical_sha256
from NepTrain.runtime.persistence import atomic_write_json, atomic_write_text
from .state import STAGE_DIR_NAMES, StageName, WorkflowError


def finish_rewind(ws) -> None:
    journal = ws.internal_dir / "restart.json"
    if not journal.is_file():
        return
    plan = json.loads(journal.read_text())
    archive = ws.root / plan["archive"]
    for relative in plan["move"]:
        src, dst = ws.root / relative, archive / relative
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
    if plan.get("epoch"):
        atomic_write_text(ws.internal_dir / "task-epoch", plan["epoch"])
    if plan["reuse"]:
        marker = ws.root / plan["reuse"]
        atomic_write_json(
            marker, {"archive": plan["archive"], "bundles": plan["bundles"]}
        )
    if plan.get("approved"):
        atomic_write_json(ws.internal_dir / "approved_config.json", plan["approved"])
    atomic_write_json(ws.state_store.ledger_file, plan["ledger"])
    atomic_write_json(ws.state_store.state_file, plan["state"])
    for saved in (archive / "published").glob("*"):
        dst = archive / "latest" / saved.name
        saved.replace(dst)
    ws.latest_dir.mkdir(exist_ok=True)
    if plan.get("latest"):
        latest = plan["latest"]
        ws.update_latest(
            generation=latest["generation"],
            model_path=Path(latest["model"]),
            train_path=Path(latest["dataset"]),
            metrics=latest["metrics"],
            summary_markdown=latest["summary"],
        )

    journal.unlink()


def archive_rewind(
    ws, state, ledger, record, stages, *, tasks, changes, force=False, pre_cancel_state=None
) -> str:
    gen = record.generation
    stage = StageName(stages[0])
    active = state.active_run
    generation = ws.generation_dir(gen)
    archive = ws.internal_dir / "history" / ("restart-" + uuid4().hex)
    archive.mkdir(parents=True)
    relative_archive = str(archive.relative_to(ws.root))
    if pre_cancel_state is not None:
        atomic_write_json(archive / "pre-cancel-state.json", pre_cancel_state)
    paths = [generation / STAGE_DIR_NAMES[StageName(st)] for st in stages]
    paths.extend(
        [generation / "summary.json", ws.generation_config_file(gen), ws.latest_dir]
    )
    paths.extend(
        p
        for p in ws.generations_dir.glob("g[0-9]*")
        if p.name[1:].isdigit() and int(p.name[1:]) > gen
    )
    paths = [p for p in paths if p.exists()]
    for link in ws.latest_dir.glob("*"):
        if link.is_symlink() and link.is_file():
            dst = archive / "published" / link.name
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(link, dst)
    for src in (
        ws.state_store.state_file,
        ws.state_store.ledger_file,
        ws.project_file,
        ws.internal_dir / "approved_config.json",
    ):
        if src.exists():
            dst = archive / src.relative_to(ws.root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    # Stage run links are relative. Mirror their bundles under the same paths
    # in history so a later attempt cannot overwrite the archived calculation.
    bundles = set()
    for directory in paths:
        for link in directory.rglob("*") if directory.is_dir() else ():
            if link.is_symlink():
                target = link.resolve()
                bundle = target.parent
                if (
                    bundle.is_relative_to(ws.internal_dir)
                    and (bundle / "task.json").is_file()
                ):
                    bundles.add(bundle)
    successful = {}
    stage_dir = generation / STAGE_DIR_NAMES[stage]
    if active:
        for item in active.tasks:
            bundle = Path(item.bundle_dir)
            if bundle.is_dir() and bundle.parent == ws.tasks_dir:
                bundles.add(bundle)
                if (
                    active.generation == gen
                    and active.stage == stage.value
                    and item.collected
                ):
                    successful[bundle.name] = str(bundle.relative_to(ws.root))
    report = stage_dir / (
        "attempts.json" if stage == StageName.EXPLORE else "report.json"
    )
    if stage in (StageName.EXPLORE, StageName.LABEL) and report.is_file():
        data = json.loads(report.read_text())
        for row in data.get("attempts", data.get("batches", [])):
            if row.get("completed") or row.get("status") == "completed":
                link = ws.root / row["run_dir"]
                if link.is_symlink() and link.resolve().parent in bundles:
                    bundle = link.resolve().parent
                    successful[bundle.name] = str(bundle.relative_to(ws.root))
    for bundle in bundles:
        dst = archive / bundle.relative_to(ws.root)
        shutil.copytree(bundle, dst, symlinks=True, copy_function=shutil.copyfile)

    for later in list(ledger.generations):
        if later > gen:
            del ledger.generations[later]
    for st in stages:
        record.stages.pop(st, None)
    record.accepted = record.disposition = None
    record.complete = False
    ledger.generations[gen] = record
    ledger.latest_accepted_generation = max(
        (g for g, r in ledger.generations.items() if r.complete and r.accepted),
        default=None,
    )
    ledger.audit_log.append(
        dict(
            action="restart",
            generation=gen,
            from_stage=stage.value,
            tasks=tasks,
            archive=relative_archive,
            dropped_stages=stages,
        )
    )
    state.current_generation, state.current_stage = gen, stage.value
    state.active_run, state.pause_reason = None, None
    state.run_state = "stopped"
    state.reason = f"Rewound g{gen:03d} to {stage.value}."
    reuse = tasks == "failed" and stage in (StageName.EXPLORE, StageName.LABEL)
    # Local runs have no immutable bundle IDs. Reuse them only with identical
    # approved settings; distributed runs additionally match task input hashes.
    config = load_project_config(ws.project_file).to_dict()
    fields = {entry["field"] for entry in changes}
    current_hash = canonical_sha256(config)
    if record.config_sha256 and record.config_sha256 != current_hash:
        snapshot = ws.generation_config_file(gen)
        if snapshot.is_file():
            from NepTrain.config.diff import review_config_changes

            old = load_project_config(snapshot).to_dict()
            fields.update(
                c.field
                for c in review_config_changes(
                    old, config, allow_protocol_change=True
                ).changes
            )
        else:
            reuse = False
    for field in fields:
        if field in {
            "labeling.max_concurrent",
            "execution.poll_interval",
            "workflow.max_model_generations",
        }:
            continue
        if field.startswith("notifications.") or (
            field.startswith("execution.targets.")
            and field.rsplit(".", 1)[-1]
            in {"partition", "qos", "time", "memory_ladder", "tasks_per_job"}
        ):
            continue
        reuse = False
    epoch = None
    if force:
        # An abandoned local or remote worker can still write to its original bundle.
        epoch = uuid4().hex
        state.instance_id = epoch
    record.config_sha256 = current_hash
    approved = None
    if changes:
        approved = config_with_content_hashes(
            load_project_config(ws.project_file).to_dict(), ws.root
        )
        state.config_revision += 1
        state.config_sha256 = canonical_sha256(approved)
        ledger.audit_log.append(
            {
                "action": "config_updated",
                "revision": state.config_revision,
                "changes": changes,
            }
        )
    latest = None
    accepted = ledger.generations.get(ledger.latest_accepted_generation)
    if accepted:
        artifacts = accepted.all_artifacts()
        dataset = artifacts.get("dataset_train") or artifacts.get("train_xyz")
        if dataset and artifacts.get("active_model"):
            metrics = accepted.stages.get(StageName.DATASET.value)
            latest = dict(
                generation=accepted.generation,
                model=artifacts["active_model"],
                dataset=dataset,
                metrics=metrics.metrics if metrics else {},
                summary=f"# NepTrain Workflow Summary\n\nLatest accepted generation: g{accepted.generation:03d}\n",
            )
    plan = {
        "latest": latest,
        "approved": approved,
        "epoch": epoch,
        "archive": relative_archive,
        "move": [str(p.relative_to(ws.root)) for p in paths],
        "bundles": successful,
        "state": state.to_dict(),
        "ledger": ledger.to_dict(),
        "reuse": str((stage_dir / "restart-source.json").relative_to(ws.root))
        if reuse
        else None,
    }
    atomic_write_json(ws.internal_dir / "restart.json", plan)
    finish_rewind(ws)
    return relative_archive


def restart_source(stage_dir: Path, root: Path) -> tuple[Path | None, dict[str, Path]]:
    marker = stage_dir / "restart-source.json"
    if not marker.is_file():
        return None, {}
    data = json.loads(marker.read_text())
    archive = (root / data["archive"]).resolve()
    if not archive.is_relative_to(root / ".neptrain" / "history"):
        raise WorkflowError("invalid restart history path")
    bundles = {
        name: (archive / relative).resolve()
        for name, relative in data["bundles"].items()
    }
    if any(
        not p.is_relative_to(archive) or p.name != name for name, p in bundles.items()
    ):
        raise WorkflowError("invalid archived task path")
    return archive / stage_dir.relative_to(root), bundles
