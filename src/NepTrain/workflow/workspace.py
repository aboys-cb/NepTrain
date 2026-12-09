"""Layout v5 workflow filesystem workspace.

Human-first, ordered, zero-duplication directory layout:
  my-workflow/
  ├── project.yaml           # Mutable user config (comments preserved)
  ├── latest/                # Single-level entry point: nep.txt, train.xyz, summary.md, metrics.json
  ├── inputs/                # Frozen initial inputs (preserving original filenames)
  ├── generations/
  │   └── g001/
  │       ├── config.yaml
  │       ├── summary.json
  │       ├── 01_train/      # run/
  │       ├── 02_explore/    # runs/<route>__<struct>__T300__r1/
  │       ├── 03_select/     # plots/pca.png
  │       ├── 04_label/      # runs/batch_001/
  │       ├── 05_evaluate/   # plots/parity.png
  │       └── 06_dataset/    # train.xyz, anchors.xyz, signals.json
  ├── logs/controller.log
  └── .neptrain/             # Pure machine state + hardlink ContentStore + task bundles
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

from NepTrain.config.loader import save_project_config
from NepTrain.config.schema import ProjectConfig
from NepTrain.runtime.persistence import (
    ContentStore,
    atomic_copy_file,
    atomic_symlink,
    atomic_write_json,
    atomic_write_text,
)
from .state import STAGE_DIR_NAMES, StageName, StateStore, WorkflowError


LAYOUT_VERSION = 5


def _copy_dir_preserving_names(source: Path, destination: Path) -> None:
    if source.is_file():
        atomic_copy_file(source, destination)
        return
    if not source.is_dir():
        raise WorkflowError(f"workflow input path does not exist: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.rglob("*")):
        rel = item.relative_to(source)
        target = destination / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            atomic_copy_file(item, target)


@dataclass(frozen=True)
class WorkflowWorkspace:
    """Single source of truth for every path in a Layout v5 workflow directory."""

    root: Path

    @classmethod
    def create(cls, root: str | Path) -> "WorkflowWorkspace":
        ws = cls(Path(root).expanduser().resolve())
        if ws.root.exists() and any(ws.root.iterdir()):
            raise WorkflowError(f"workflow directory is not empty: {ws.root}")
        for directory in (
            ws.inputs_dir,
            ws.latest_dir,
            ws.generations_dir,
            ws.logs_dir,
            ws.internal_dir,
            ws.locks_dir,
            ws.store_dir,
            ws.tasks_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            ws.layout_file,
            {
                "layout": "neptrain.workflow",
                "version": LAYOUT_VERSION,
            },
        )
        atomic_write_text(
            ws.root / "README.md",
            "# NepTrain Workflow (Layout v5)\n\n"
            "- `project.yaml`: Active configuration (editable when paused or stopped; comments preserved).\n"
            "- `latest/`: Latest activated `nep.txt`, `train.xyz`, `summary.md`, and `metrics.json`.\n"
            "- `inputs/`: Initial frozen inputs.\n"
            "- `generations/g001..gNNN/`: Ordered stage directories (`01_train` .. `06_dataset`) with per-generation `config.yaml`.\n"
            "- `logs/`: Controller logs.\n"
            "- `.neptrain/`: Managed internal state, content-addressed hardlink store, and execution task bundles.\n\n"
            "Common commands:\n"
            "- `neptrain workflow status . --jobs`\n"
            "- `neptrain workflow resume .`\n"
            "- `neptrain workflow accept .`  (activate rolled-back candidate and continue)\n"
            "- `neptrain workflow restart . --from train`\n"
            "- `neptrain workflow extend . 15`\n"
            "- `neptrain workflow stop .`\n",
        )
        return ws

    @classmethod
    def locate(cls, path: str | Path) -> "WorkflowWorkspace":
        candidate = Path(path).expanduser().resolve()
        if candidate.is_file():
            candidate = candidate.parent
        layout_file = candidate / ".neptrain" / "layout.json"
        if not layout_file.is_file():
            raise WorkflowError(f"NepTrain Layout v5 workflow not found at: {candidate}")
        data = json.loads(layout_file.read_text(encoding="utf-8"))
        if data.get("layout") != "neptrain.workflow" or int(data.get("version", 0)) != LAYOUT_VERSION:
            raise WorkflowError(
                f"unsupported workflow layout version at {candidate}: expected v{LAYOUT_VERSION}"
            )
        ws = cls(candidate)
        if (ws.internal_dir / "restart.json").is_file():
            from .restart import finish_rewind
            from NepTrain.runtime.persistence import file_lock
            with file_lock(ws.control_lock):
                finish_rewind(ws)
        return ws

    # Top-level directories
    @property
    def project_file(self) -> Path:
        return self.root / "project.yaml"

    @property
    def latest_dir(self) -> Path:
        return self.root / "latest"

    @property
    def inputs_dir(self) -> Path:
        return self.root / "inputs"

    @property
    def generations_dir(self) -> Path:
        return self.root / "generations"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def controller_log(self) -> Path:
        return self.logs_dir / "controller.log"

    # Internal machine paths
    @property
    def internal_dir(self) -> Path:
        return self.root / ".neptrain"

    @property
    def layout_file(self) -> Path:
        return self.internal_dir / "layout.json"

    @property
    def locks_dir(self) -> Path:
        return self.internal_dir / "locks"

    @property
    def control_lock(self) -> Path:
        return self.locks_dir / "control.lock"

    @property
    def daemon_lock(self) -> Path:
        return self.locks_dir / "daemon.lock"

    @property
    def store_dir(self) -> Path:
        return self.internal_dir / "store"

    @property
    def tasks_dir(self) -> Path:
        epoch = self.internal_dir / "task-epoch"
        if epoch.is_file():
            return self.internal_dir / "attempts" / epoch.read_text().strip() / "tasks"
        return self.internal_dir / "tasks"

    @property
    def controller_pid(self) -> Path:
        return self.internal_dir / "controller.pid"

    @property
    def stop_request(self) -> Path:
        return self.internal_dir / "stop-request.pid"

    @property
    def notification_state(self) -> Path:
        return self.internal_dir / "notifications.json"

    @property
    def store(self) -> ContentStore:
        return ContentStore(self.store_dir)

    @property
    def state_store(self) -> StateStore:
        return StateStore(self.internal_dir)

    # Generation & stage paths
    def generation_dir(self, generation: int) -> Path:
        return self.generations_dir / f"g{int(generation):03d}"

    def stage_dir(self, generation: int, stage: StageName | str) -> Path:
        st = StageName(stage) if isinstance(stage, str) else stage
        path = self.generation_dir(generation) / STAGE_DIR_NAMES[st]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def generation_config_file(self, generation: int) -> Path:
        return self.generation_dir(generation) / "config.yaml"

    def publish_artifact(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        hardlink: bool = True,
    ) -> tuple[str, Path]:
        """Deduplicate immutable artifacts in .neptrain/store and materialize cleanly."""
        return self.store.materialize(source, destination, hardlink=hardlink)

    def link_run(
        self,
        generation: int,
        stage: StageName | str,
        target_dir: Path,
        *,
        run_name: str | None = None,
    ) -> Path:
        """Create uniform ``run/`` (single) or ``runs/<name>/`` (batch) symlink."""
        stage_root = self.stage_dir(generation, stage)
        if run_name:
            link = stage_root / "runs" / run_name
        else:
            link = stage_root / "run"
        link.parent.mkdir(parents=True, exist_ok=True)
        rel_target = os.path.relpath(target_dir.resolve(), start=link.parent.resolve())
        return atomic_symlink(rel_target, link)

    def snapshot_initial_inputs(self, config: ProjectConfig) -> ProjectConfig:
        """Freeze initial user inputs into inputs/ preserving original filenames."""
        raw = config.to_dict()

        def copy_file_into(src_str: str | None, subdir: str, fixed_name: str | None = None) -> str | None:
            if not src_str or src_str == "auto":
                return src_str
            src = Path(src_str)
            if not src.is_file():
                return src_str
            name = fixed_name or src.name
            dst = self.inputs_dir / subdir / name if subdir else self.inputs_dir / name
            atomic_copy_file(src, dst)
            return str(dst.relative_to(self.root))

        raw["training"]["initial_path"] = copy_file_into(
            raw["training"].get("initial_path"), "", "initial_train.xyz"
        )
        for key in ("config_path", "test_path", "response_path", "supplement_path"):
            if raw["training"].get(key):
                role_dir = key.removesuffix("_path")
                raw["training"][key] = copy_file_into(
                    raw["training"][key], f"training/{role_dir}"
                )

        for route in raw["sampling"]["routes"]:
            rid = route["id"]
            route["template_path"] = copy_file_into(
                route["template_path"], f"routes/{rid}"
            )
            new_structs: list[str] = []
            used_names: set[str] = set()
            for raw_s in route["structures"]:
                src = Path(raw_s)
                base_name = src.name
                candidate_name = base_name
                suffix_idx = 2
                while candidate_name in used_names:
                    candidate_name = f"{src.stem}_{suffix_idx}{src.suffix}"
                    suffix_idx += 1
                used_names.add(candidate_name)
                dst = self.inputs_dir / "routes" / rid / "structures" / candidate_name
                _copy_dir_preserving_names(src, dst)
                new_structs.append(str(dst.relative_to(self.root)))
            route["structures"] = new_structs

        for key in ("input_path", "potcar_manifest_path", "resource_manifest_path", "model_path"):
            if raw["labeling"].get(key):
                role_dir = key.removesuffix("_path")
                raw["labeling"][key] = copy_file_into(
                    raw["labeling"][key], f"dft/{role_dir}"
                )

        if raw.get("evaluation", {}).get("validation_path"):
            raw["evaluation"]["validation_path"] = copy_file_into(
                raw["evaluation"]["validation_path"], "validation"
            )

        for tname, tcfg in raw["execution"]["targets"].items():
            setup = tcfg.get("setup_script")
            if setup and setup != "auto" and Path(setup).is_file():
                tcfg["setup_script"] = copy_file_into(setup, "env", f"{tname}.sh")

        snap = ProjectConfig.from_mapping(raw)
        save_project_config(snap, self.project_file)
        return snap

    def update_latest(
        self,
        *,
        generation: int,
        model_path: Path,
        train_path: Path,
        metrics: Mapping[str, Any],
        summary_markdown: str,
    ) -> None:
        """Atomically update the clean single-level latest/ directory."""
        self.latest_dir.mkdir(parents=True, exist_ok=True)
        for filename, source in (("nep.txt", model_path), ("train.xyz", train_path)):
            rel = os.path.relpath(source.resolve(), start=self.latest_dir.resolve())
            atomic_symlink(rel, self.latest_dir / filename)
        atomic_write_json(
            self.latest_dir / "metrics.json",
            {"generation": generation, **dict(metrics)},
        )
        atomic_write_text(self.latest_dir / "summary.md", summary_markdown)
