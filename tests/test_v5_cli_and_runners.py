"""Unit tests for v5 CLI surface, teacher model runners, task bundles, persistence, and notifications."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator

from NepTrain.backends.runners._labeling import label_with_calculator, validated_model_path
from NepTrain.cli.cli import _build_parser as build_parser, main as cli_main
from NepTrain.config.schema import FeishuConfig
from NepTrain.runtime.bundle import (
    SharedBundleInput,
    build_task_bundle,
    load_task_result,
    verify_task_bundle,
    write_task_result,
)
from NepTrain.runtime.persistence import atomic_write_json, file_lock, staged_output
from NepTrain.runtime.protocol import PermanentExecutionError
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.notifications import WorkflowNotifier, redact_webhook_text, send_feishu_card


def test_teacher_runner_labeling_contract_virial_and_guards(tmp_path: Path):
    # validated_model_path checks existence, device, precision
    model_file = tmp_path / "mace.model"
    model_file.write_text("dummy\n", encoding="utf-8")
    assert validated_model_path(model_file, "cpu", "float32", backend="mace", error_type=RuntimeError) == model_file.resolve()
    with pytest.raises(RuntimeError, match="does not exist"):
        validated_model_path(tmp_path / "missing.model", "cpu", "float32", backend="mace", error_type=RuntimeError)
    with pytest.raises(RuntimeError, match="device must be"):
        validated_model_path(model_file, "tpu", "float32", backend="mace", error_type=RuntimeError)
    with pytest.raises(RuntimeError, match="precision must be"):
        validated_model_path(model_file, "cpu", "float16", backend="mace", error_type=RuntimeError)

    # Dummy ASE calculator returning known energy, forces, and Voigt stress
    class _FixedCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties, system_changes)
            self.results = {
                "energy": -12.5,
                "forces": np.ones((len(atoms), 3), dtype=float) * 0.25,
                "stress": np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0], dtype=float),
            }

    al = bulk("Al", "fcc", a=4.05)
    vol = abs(al.get_volume())
    src = write_extxyz(tmp_path / "in.xyz", [al])
    out = tmp_path / "out.xyz"
    labeled = label_with_calculator(
        src, out, lambda: _FixedCalc(), backend="mace", error_type=RuntimeError
    )
    assert len(labeled) == 1
    persisted = read_structures(out)[0]
    assert persisted.get_potential_energy() == pytest.approx(-12.5)
    # virial = -stress * volume
    expected_virial = np.diag([-0.1 * vol, -0.2 * vol, -0.3 * vol])
    assert np.allclose(persisted.info["virial"], expected_virial, atol=1e-6)

    # Rejects spin inputs and non-periodic inputs
    spin_al = al.copy()
    spin_al.arrays["spin"] = np.array([[0.0, 0.0, 2.0]])
    spin_src = write_extxyz(tmp_path / "spin.xyz", [spin_al])
    with pytest.raises(RuntimeError, match="magnetic forces"):
        label_with_calculator(spin_src, tmp_path / "o2.xyz", lambda: _FixedCalc(), backend="mace", error_type=RuntimeError)

    non_pbc = al.copy()
    non_pbc.pbc = (True, True, False)
    npbc_src = write_extxyz(tmp_path / "npbc.xyz", [non_pbc])
    with pytest.raises(RuntimeError, match="periodic boundary conditions"):
        label_with_calculator(npbc_src, tmp_path / "o3.xyz", lambda: _FixedCalc(), backend="mace", error_type=RuntimeError)


def test_task_bundle_checksum_tamper_and_path_traversal_defense(tmp_path: Path):
    src = tmp_path / "input.txt"
    src.write_text("hello world\n", encoding="utf-8")
    bundle = build_task_bundle(
        tmp_path / "tasks",
        kind="stage_train",
        payload={"backend": "toy"},
        input_files={"input.txt": src},
    )
    desc = verify_task_bundle(bundle.bundle_dir)

    # Tamper input file -> checksum mismatch caught!
    in_rel = desc["inputs"]["input.txt"]["path"]
    (bundle.bundle_dir / in_rel).write_text("tampered\n", encoding="utf-8")
    with pytest.raises(PermanentExecutionError, match="checksum mismatch"):
        verify_task_bundle(bundle.bundle_dir)

    # Valid result + path-traversal defense in load_task_result
    out_f = bundle.bundle_dir / "output" / "model.txt"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text("nep4 1 Al\n", encoding="utf-8")
    write_task_result(bundle.bundle_dir, task_id=bundle.task_id, artifacts={"model": out_f}, metrics={"ok": 1})
    data, arts = load_task_result(bundle.bundle_dir)
    assert data["metrics"]["ok"] == 1
    assert arts["model"] == out_f.resolve()

    # Path traversal attempt in result.json MUST be rejected!
    res_file = bundle.bundle_dir / "result.json"
    bad_res = json.loads(res_file.read_text(encoding="utf-8"))
    bad_res["artifacts"]["model"]["path"] = "../../outside.txt"
    atomic_write_json(res_file, bad_res)
    with pytest.raises(PermanentExecutionError, match="escapes bundle root"):
        load_task_result(bundle.bundle_dir)


@pytest.mark.parametrize("hardlink", [True, False])
def test_shared_bundle_inputs_keep_identity_and_snapshot_bytes(tmp_path, monkeypatch, hardlink):
    source = tmp_path / "active_nep.txt"
    source.write_bytes(b"model")
    plain = build_task_bundle(
        tmp_path / "plain", kind="md", payload={}, input_files={"nep.txt": source}
    )
    shared = SharedBundleInput.snapshot(source, tmp_path / "shared")
    source.write_bytes(b"different model")

    if not hardlink:
        def unsupported(src, dst):
            raise OSError(errno.EXDEV, "different filesystems")

        monkeypatch.setattr(os, "link", unsupported)

    bundles = [
        build_task_bundle(path, kind="md", payload={}, input_files={"nep.txt": shared})
        for path in (tmp_path / "optimized-a", tmp_path / "optimized-b")
    ]
    model_paths = [bundle.bundle_dir / "inputs/nep.txt" for bundle in bundles]
    shared.path.unlink()

    assert model_paths[0].samefile(model_paths[1]) is hardlink
    for bundle, model_path in zip(bundles, model_paths):
        assert bundle.task_id == plain.task_id
        assert bundle.descriptor_sha256 == plain.descriptor_sha256
        assert verify_task_bundle(bundle.bundle_dir) == plain.descriptor
        assert model_path.read_bytes() == b"model"
        assert model_path.stat().st_mode & 0o222 == 0


def test_persistence_staged_output_rollback_and_file_lock_pid(tmp_path: Path):
    target = tmp_path / "data.txt"
    target.write_text("original-safe-content\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        with staged_output(target) as tmp:
            tmp.write_text("partial-corrupt", encoding="utf-8")
            raise RuntimeError("boom")
    # Original file remains completely intact after failure!
    assert target.read_text(encoding="utf-8") == "original-safe-content\n"

    lock_path = tmp_path / "test.lock"
    with file_lock(lock_path):
        assert lock_path.read_text(encoding="utf-8").strip() == str(os.getpid())
    assert lock_path.read_text(encoding="utf-8").strip() == ""


def test_cli_surface_init_doctor_resources_perturb_migrate_and_model_worker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # workflow init -> creates starter project.yaml
    proj_dir = tmp_path / "new_proj"
    assert (
        cli_main(
            [
                "workflow",
                "init",
                "-d",
                str(proj_dir),
                "--profile",
                "local",
                "--md-backend",
                "lammps",
                "--labeling-backend",
                "vasp",
                "--json",
            ]
        )
        == 0
    )
    init_out = json.loads(capsys.readouterr().out)
    assert Path(init_out["project"]).is_file()

    # doctor --json
    assert cli_main(["doctor", "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "checks" in doc_out

    # resources pin --json
    pot_root = tmp_path / "pot"
    (pot_root / "Al").mkdir(parents=True)
    (pot_root / "Al" / "POTCAR").write_text("PAW_PBE Al\nTITEL = PAW_PBE Al\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    assert (
        cli_main(
            [
                "resources",
                "pin",
                "--backend",
                "vasp",
                "--root",
                str(pot_root),
                "--elements",
                "Al",
                "-o",
                str(manifest),
                "--json",
            ]
        )
        == 0
    )
    assert manifest.is_file()
    capsys.readouterr()

    # perturb --json
    al_in = write_extxyz(tmp_path / "al.xyz", [bulk("Al", "fcc", a=4.05)])
    al_pert = tmp_path / "pert.xyz"
    assert cli_main(["perturb", str(al_in), "-n", "3", "-o", str(al_pert), "--json"]) == 0
    pert_out = json.loads(capsys.readouterr().out)
    assert pert_out["generated_count"] == 3

    # data migrate-spin --json
    legacy = Atoms("Fe", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True)
    legacy.arrays["spins"] = np.array([[0.0, 0.0, 2.0]])
    legacy_path = write_extxyz(tmp_path / "leg.xyz", [legacy])
    mig_path = tmp_path / "mig.xyz"
    assert cli_main(["data", "migrate-spin", str(legacy_path), "-o", str(mig_path), "--json"]) == 0
    assert "spin" in read_structures(mig_path)[0].arrays
    capsys.readouterr()

    # model-worker parser supports mace / deepmd / tace
    parser = build_parser()
    for backend in ("mace", "deepmd", "tace"):
        parsed = parser.parse_args(
            ["model-worker", backend, "--model", "m.pt", "--input", "in.xyz", "--output", "out.xyz"]
        )
        assert parsed.backend == backend

    # WorkflowNotifier disables cleanly when config is None, and webhook secrets are redacted
    notifier = WorkflowNotifier(None, tmp_path / "notif.json")
    notifier.notify("title", ["line1"])
    notifier.close()

    feishu = FeishuConfig(
        webhook="https://open.feishu.cn/open-apis/bot/v2/hook/secret-token-123456",
        secret="my-signing-secret",
    )
    redacted = redact_webhook_text(
        "failed posting to https://open.feishu.cn/open-apis/bot/v2/hook/secret-token-123456 with my-signing-secret",
        feishu,
    )
    assert "secret-token-123456" not in redacted
    assert "my-signing-secret" not in redacted


@pytest.mark.parametrize(
    ("receipt", "expected"),
    [
        (b'{"code":0}', True),
        (b'{"StatusCode":0}', True),
        (b'{"code":19021,"StatusCode":0}', False),
        (b'not JSON', False),
    ],
)
def test_feishu_delivery_requires_success_receipt(receipt, expected):
    config = FeishuConfig(webhook="https://open.feishu.cn/open-apis/bot/v2/hook/test")
    pool = SimpleNamespace(request=lambda *a, **kw: SimpleNamespace(status=200, data=receipt))

    ok, _ = send_feishu_card(config, title="test", lines=[], pool=pool)

    assert ok is expected


def test_cli_human_readable_renderers_and_json_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from NepTrain.cli.render import format_error, format_output

    # Doctor human-readable output formats checks cleanly (no raw JSON list dump)
    doc_payload = {
        "ok": True,
        "error_count": 0,
        "warning_count": 1,
        "checks": [
            {"name": "python:ase", "status": "ok", "detail": "available"},
            {"name": "workflow:convergence", "status": "warning", "detail": "disabled"},
        ],
    }
    doc_text = format_output(doc_payload, kind="doctor", as_json=False, color=False)
    assert "NepTrain Doctor" in doc_text
    assert "[PASS]" in doc_text
    assert "[ OK ]" in doc_text
    assert "[WARN]" in doc_text
    assert '"name":' not in doc_text

    # Workflow status renders aligned evaluations + active jobs tables & next steps
    st_payload = {
        "workflow_id": "demo-wf",
        "root": "/tmp/demo-wf",
        "run_state": "running",
        "pause_reason": None,
        "reason": "",
        "generation": 2,
        "sampling_budget": 6,
        "current_stage": "label",
        "controller_pid": 12345,
        "completed_generations": 1,
        "latest_model": "/tmp/demo-wf/latest/nep.txt",
        "latest_train": None,
        "muted_scenarios": [],
        "recent_evaluations": [
            {
                "generation": 1,
                "kind": "acquisition",
                "dataset_count": 14,
                "added_count": 4,
                "metrics": {"energy_rmse": 0.00123456, "force_rmse": 0.025},
                "streak": 1,
                "production_ready": False,
            }
        ],
        "active_jobs": [
            {
                "generation": 2,
                "stage": "label",
                "item_id": "batch_001",
                "display_name": "batch_001",
                "target": "slurm_cpu",
                "job_id": "8812_1",
                "status": "running",
                "memory_tier": 0,
                "detail": "RUNNING",
            }
        ],
        "next_actions": ["neptrain workflow status /tmp/demo-wf --jobs"],
    }
    st_text = format_output(st_payload, kind="workflow_status", as_json=False, color=False)
    assert "NepTrain Workflow · demo-wf  [RUNNING]" in st_text
    assert "Evaluations" in st_text
    assert "g001" in st_text
    assert "14 (+4)" in st_text
    assert "Active Jobs" in st_text
    assert "8812_1" in st_text
    assert "None" not in st_text
    assert "[]" not in st_text
    assert "MForce_RMSE" not in st_text
    assert "Muted Scenarios" not in st_text

    muted = ["route-a", "route-b", "route-c"]
    with_muted = {**st_payload, "muted_scenarios": muted}
    assert ", ".join(muted) in format_output(with_muted, kind="workflow_status", color=False)
    muted.append("route-d")
    summary = format_output(with_muted, kind="workflow_status", color=False)
    assert "4 (full list: --json)" in summary
    assert "route-a" not in summary
    full = format_output(with_muted, kind="workflow_status", as_json=True)
    assert json.loads(full)["muted_scenarios"] == muted

    legacy_error = "TimeoutExpired: Command " + "old-bundle-path " * 40000 + "timed out after 120 seconds"
    large = {**st_payload, "reason": legacy_error,
             "recent_evaluations": st_payload["recent_evaluations"] * 5,
             "active_jobs": st_payload["active_jobs"] * 1000, "task_counts": {"running": 1000}}
    compact = format_output(large, kind="workflow_status", color=False)
    assert "timed out after 120 seconds" in compact and "old-bundle-path" not in compact
    assert compact.count("8812_1") == 12 and compact.count("14 (+4)") == 1
    assert "1000 running" in compact and "--jobs --json" in compact
    assert json.loads(format_output(large, kind="workflow_status", as_json=True))["reason"] == legacy_error

    # Spin workflow always displays Mode: spin and MForce_RMSE column
    spin_payload = {
        **st_payload,
        "spin": True,
        "recent_evaluations": [
            {
                "generation": 1,
                "kind": "acquisition",
                "dataset_count": 14,
                "added_count": 4,
                "metrics": {"energy_rmse": 0.01, "force_rmse": 0.05, "mforce_rmse": 0.0234},
                "streak": 1,
                "production_ready": False,
            }
        ],
    }
    spin_text = format_output(spin_payload, kind="workflow_status", as_json=False, color=False)
    assert "Mode" in spin_text and "spin" in spin_text
    assert "MForce_RMSE" in spin_text
    assert "0.0234" in spin_text

    # Smoke defaults to human-readable; --json emits valid JSON
    assert cli_main(["smoke", "-o", str(tmp_path / "smoke_human")]) == 0
    smoke_human = capsys.readouterr().out
    assert "NepTrain Smoke Verification" in smoke_human
    assert "[PASS]" in smoke_human
    assert "Evaluations" in smoke_human

    assert cli_main(["smoke", "-o", str(tmp_path / "smoke_json"), "--json"]) == 0
    smoke_json = json.loads(capsys.readouterr().out)
    assert smoke_json["ok"] is True

    # ANSI colors appear when explicitly enabled and stay absent when color=False
    colored = format_error("boom", as_json=False, color=True)
    plain = format_error("boom", as_json=False, color=False)
    assert "\x1b[" in colored
    assert plain == "Error: boom"
    assert json.loads(format_error("boom", as_json=True)) == {"ok": False, "error": "boom"}
