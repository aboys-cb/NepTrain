from pathlib import Path

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np
import pytest

from NepTrain.backends.labeling.resource_selection import resolve_manifest
from NepTrain.cli.cli import main
from NepTrain.config.loader import load_project_config, load_yaml_mapping, save_project_config
from NepTrain.scientific.xyz import write_extxyz


def material(root, symbols):
    (root / "structures").mkdir(parents=True)
    frame = Atoms(symbols, positions=[[0, 0, 0], [1.7, 1.7, 1.7]], cell=[4, 4, 4], pbc=True)
    write_extxyz(root / "structures/start.xyz", [frame])
    frame.calc = SinglePointCalculator(frame, energy=-2.0, forces=np.zeros((2, 3)))
    frame.info["virial"] = np.zeros((3, 3))
    write_extxyz(root / "train.xyz", [frame])


def potcar(root, variant):
    symbol = variant.split("_")[0]
    folder = root / variant
    folder.mkdir(parents=True)
    (folder / "POTCAR").write_text(f"TITEL = PAW_PBE {variant}\nVRHFIN ={symbol}:\n")


def test_prepare_then_change_material_on_same_cluster(tmp_path, capsys):
    first, second = tmp_path / "FeCo", tmp_path / "FeNi"
    material(first, "FeCo")
    material(second, "FeNi")
    for variant in ("Fe_pv", "Fe_sv", "Co", "Ni"):
        potcar(tmp_path / "pot", variant)
    (first / "INCAR").write_text("ENCUT = 520\n")
    (first / "env-gpu.sh").write_text("# existing setup\n")
    assert main(["workflow", "init", "-d", str(first)]) == 0
    assert (first / "INCAR").read_text() == "ENCUT = 520\n"
    project = first / "project.yaml"
    cfg = load_yaml_mapping(project)
    cfg["labeling"]["resource_path"] = "../pot"
    cfg["execution"]["targets"]["cpu"]["partition"] = "cpu"
    cfg["execution"]["targets"]["gpu"]["partition"] = "gpu"
    save_project_config(cfg, project)
    assert main(["workflow", "run", str(project), "--prepare-only"]) == 2
    assert "Fe_sv/POTCAR" in capsys.readouterr().err
    assert not (first / first.name).exists()
    cfg["labeling"]["resources"] = {"Fe": "Fe_pv/POTCAR"}
    save_project_config(cfg, project)
    assert main(["workflow", "run", str(project), "--prepare-only"]) == 0
    assert "Fe_pv/POTCAR" in capsys.readouterr().out
    assert main(["workflow", "init", "--from", str(project), "-d", str(second)]) == 0
    new = load_project_config(second / "project.yaml")
    assert new.labeling.resources == {"Fe": "Fe_pv/POTCAR", "Co": "Co/POTCAR"}
    assert new.execution.targets["gpu"].setup_script == str(second / "env-gpu.sh")
    assert (second / "env-gpu.sh").read_bytes() == (first / "env-gpu.sh").read_bytes()
    assert new.training.initial_path == str(second / "train.xyz")
    assert "type 2 Fe Ni" in (second / "nep.in").read_text()
    assert main(["workflow", "run", str(second / "project.yaml"), "--prepare-only"]) == 0
    frozen = load_project_config(second / second.name / "project.yaml")
    assert Path(frozen.labeling.potcar_manifest_path).is_relative_to(second / second.name)
    assert not (second / "vasp-resources.json").exists()


def test_abacus_orbital_selection_depends_on_input(tmp_path):
    (tmp_path / "Fe.upf").write_text('<PP_HEADER element="Fe"/>')
    for name in ("Fe-a.orb", "Fe-b.orb"):
        (tmp_path / name).write_text("Element Fe")
    args = ("abacus", tmp_path, ["Fe"])
    input_file = tmp_path / "INPUT"
    input_file.write_text("basis_type pw\n")
    path = resolve_manifest(*args, {}, None, tmp_path / "cache", input_file)
    assert "orbital" not in Path(path).read_text()
    input_file.write_text("basis_type lcao\n")
    with pytest.raises(ValueError, match="multiple orbital files"):
        resolve_manifest(*args, {}, None, tmp_path / "cache", input_file)
    path = resolve_manifest(*args, {"Fe": {"orbital": "Fe-b.orb"}}, None, tmp_path / "cache", input_file)
    assert "Fe-b.orb" in Path(path).read_text()


def test_editing_resource_choice_refreshes_only_the_new_snapshot(tmp_path):
    from NepTrain.workflow.lifecycle import _adopt_project_edits
    from NepTrain.workflow.workspace import WorkflowWorkspace

    root = tmp_path / "Fe"
    material(root, "Fe2")
    for variant in ("Fe_pv", "Fe_sv"):
        potcar(tmp_path / "pot", variant)
    assert main(["workflow", "init", "--profile", "local", "-d", str(root)]) == 0
    project = root / "project.yaml"
    raw = load_yaml_mapping(project)
    raw["labeling"].update(resource_path="../pot", resources={"Fe": "Fe_pv/POTCAR"})
    save_project_config(raw, project)
    assert main(["workflow", "run", str(project), "--prepare-only"]) == 0
    workspace = WorkflowWorkspace.locate(root / "Fe")
    old = Path(load_project_config(workspace.project_file).labeling.potcar_manifest_path)
    raw = load_yaml_mapping(workspace.project_file)
    raw["labeling"]["resources"] = {"Fe": "Fe_sv/POTCAR"}
    save_project_config(raw, workspace.project_file)
    assert _adopt_project_edits(workspace, validate_only=True)
    assert Path(load_project_config(workspace.project_file).labeling.potcar_manifest_path) == old
    assert _adopt_project_edits(workspace)
    new = Path(load_project_config(workspace.project_file).labeling.potcar_manifest_path)
    assert new != old and "Fe_sv/POTCAR" in new.read_text()
    assert "Fe_pv/POTCAR" in old.read_text()


@pytest.mark.parametrize(
    ("backend", "training_setting"),
    [("torchnep", "epoch 500"), ("gpumd", "generation 10000")],
)
def test_init_selects_trainer_and_keeps_it_for_next_material(tmp_path, backend, training_setting):
    first, second = tmp_path / "FeCo", tmp_path / "FeNi"
    material(first, "FeCo")
    material(second, "FeNi")
    assert main(["workflow", "init", "--training-backend", backend, "-d", str(first)]) == 0
    project = first / "project.yaml"
    assert load_project_config(project).training.backend == backend
    assert training_setting in (first / "nep.in").read_text().splitlines()
    assert main(["workflow", "init", "--from", str(project), "-d", str(second)]) == 0
    assert load_project_config(second / "project.yaml").training.backend == backend
    assert training_setting in (second / "nep.in").read_text().splitlines()


def test_custom_run_source_changes_and_resource_reuse(tmp_path, capsys):
    first, second = tmp_path / "我的 Fe Co", tmp_path / "下一种 Fe Ni"
    material(first, "FeCo")
    material(second, "FeNi")
    for name in ("Fe_pv", "Co", "Ni"):
        potcar(tmp_path / "pot", name)
    project = first / "project.yaml"
    assert main(["workflow", "init", "--profile", "local", "--directory", str(first)]) == 0
    raw = load_yaml_mapping(project)
    assert raw["workflow"]["max_model_generations"] == 1
    raw["labeling"]["resource_path"] = "../pot"
    save_project_config(raw, project)
    run = tmp_path / "custom-output"
    preview = ["workflow", "run", str(project), "-o", str(run), "--prepare-only"]
    assert main(preview) == 0
    assert main(preview) == 0
    potcar(tmp_path / "pot", "Fe_sv")
    assert main(["workflow", "init", "--from", str(project), "-d", str(second)]) == 0
    assert load_project_config(second / "project.yaml").labeling.resources["Fe"] == "Fe_pv/POTCAR"
    for file in (first / "INCAR", first / "structures/start.xyz", first / "nep.in"):
        content = file.read_bytes()
        file.write_bytes(content + b"\n")
        assert main(preview) == 2
        assert str(file) in capsys.readouterr().err
        file.write_bytes(content)
    extra = first / "structures/new.xyz"
    extra.write_bytes((first / "structures/start.xyz").read_bytes())
    assert main(preview) == 2
    assert str(extra) in capsys.readouterr().err
    assert main(["workflow", "run", str(run), "--prepare-only"]) == 0


def test_pending_inputs_offer_the_next_command(tmp_path, capsys):
    material(tmp_path / "FeCo", "FeCo")
    root = tmp_path / "FeCo"
    (root / "train.xyz").rename(root / "seed-train.xyz")
    assert main(["workflow", "init", "-d", str(root)]) == 0
    output = capsys.readouterr().out
    assert "Label 1 seed structure" in output and "--wait -o" in output
    assert "generation budget: 1" in output
    empty = tmp_path / "中文"
    assert main(["workflow", "init", "-d", str(empty)]) == 0
    assert "will generate nep.in" in capsys.readouterr().out
    assert main(["workflow", "init", "--spin", "-d", str(tmp_path / "spin")]) == 0
    assert "Supply a spin training input" in capsys.readouterr().out


def test_spin_pw_resolves_orbitals_before_labeling(tmp_path, monkeypatch):
    import json
    from NepTrain.manual.runner import run_manual_label
    from NepTrain.config.schema import ExecutionTarget

    root = tmp_path / "spin"
    assert main(["workflow", "init", "--spin", "--labeling-backend", "abacus", "-d", str(root)]) == 0
    frame = Atoms("Fe", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True)
    frame.set_array("spin", np.array([[0., 0., 2.]]))
    seed = write_extxyz(root / "seed.xyz", [frame])
    (root / "Fe.upf").write_text('<PP_HEADER element="Fe"/>')
    args = dict(structures_source=seed, output_path=root / "labels.xyz", backend="abacus", resource_dir=root,
                input_file=root / "INPUT", target=ExecutionTarget(name="cpu", executor="slurm"))
    with pytest.raises(ValueError, match="missing orbital for Fe"):
        run_manual_label(**args)
    (root / "Fe.orb").write_text("Element Fe")
    def check_submission(**operation):
        manifest = json.loads(Path(operation["input_files"]["manifest.json"]).read_text())
        return manifest["elements"]["Fe"]["orbital"]["path"]
    monkeypatch.setattr("NepTrain.manual.runner._submit_async_operation", check_submission)
    assert run_manual_label(**args) == "Fe.orb"


def test_invalid_live_edit_polls_submitted_jobs_until_corrected(tmp_path):
    from NepTrain.runtime.protocol import TaskHandle, TaskStatus
    from NepTrain.workflow.controller import WorkflowController
    from NepTrain.workflow.state import StageRun, TaskItem
    from NepTrain.workflow.status import inspect_workflow_status
    from NepTrain.workflow.workspace import WorkflowWorkspace

    material(tmp_path, "Fe2")
    potcar(tmp_path / "pot", "Fe")
    project = tmp_path / "project.yaml"
    assert main(["workflow", "init", "--profile", "local", "-d", str(tmp_path)]) == 0
    cfg = load_yaml_mapping(project)
    cfg["labeling"]["resource_path"] = "./pot"
    save_project_config(cfg, project)
    run = tmp_path / "run"
    assert main(["workflow", "run", str(project), "-o", str(run), "--prepare-only"]) == 0
    ws = WorkflowWorkspace.locate(run)
    polled = []

    class Executor:
        def inspect_many(self, handles):
            polled.extend(h.task_id for h in handles)
            return {h.task_id: TaskStatus("running", "observed") for h in handles}

    controller = WorkflowController(ws, executor_factory=lambda target: Executor())
    state = ws.state_store.load_state()
    state.run_state = "running"
    handle = TaskHandle("active", "process", "local", str(run))
    state.active_run = StageRun(1, "train", tasks=[
        TaskItem("active", "active", "local", str(run), status="running", handle=handle.to_dict()),
        TaskItem("pending", "pending", "local", str(run)),
    ])
    ws.state_store.save_state(state)
    original = ws.project_file.read_text()
    ws.project_file.write_text(original + "\nbroken: [\n")
    state = controller.step()
    assert state.run_state == "running" and polled == ["active"]
    assert state.active_run.tasks[1].status == "pending"
    assert inspect_workflow_status(run).config_error
    ws.project_file.write_text(original)
    edited = load_yaml_mapping(ws.project_file)
    edited["sampling"]["selection"]["max_selected"] = 7
    save_project_config(edited, ws.project_file)
    state = controller.step()
    assert state.config_revision > 0 and not state.reason
    assert not inspect_workflow_status(run).config_error and controller.config.sampling.selection.max_selected == 7


def test_spin_example_validates_each_start_before_submission(tmp_path):
    import shutil
    from NepTrain.cli.doctor import run_doctor
    from NepTrain.workflow.material import prepare_material
    from NepTrain.workflow.state import WorkflowError
    from ase.io import read

    example = Path(__file__).resolve().parents[1] / "examples/workflow-abacus-deltaspin"
    base = tmp_path / "Fe"
    shutil.copytree(example, base)
    cfg = load_yaml_mapping(base / "project.yaml")
    for name, target in cfg["execution"]["targets"].items():
        target["partition"] = name
    cfg["labeling"]["resource_path"] = "."
    (base / "Fe.orb").write_text("Element Fe\n")
    (base / "Fe.upf").write_text('<PP_HEADER element="Fe"/>')
    save_project_config(cfg, base / "project.yaml")
    cfg = load_project_config(base / "project.yaml")
    seed = read(base / "seed-train.xyz")
    seed.set_array("mforce", np.zeros((len(seed), 3)))
    seed.calc = SinglePointCalculator(seed, energy=0., forces=np.zeros((len(seed), 3)))
    write_extxyz(base / "train.xyz", seed)
    prepare_material(cfg, base / "project.yaml", tmp_path / "resources")
    missing = seed.copy()
    del missing.arrays["spin"]
    del missing.arrays["mforce"]
    write_extxyz(base / "structures/extra.xyz", [seed, missing])
    with pytest.raises(WorkflowError, match=r"extra.xyz, frame 2: missing per-atom spin:R:3"):
        prepare_material(cfg, base / "project.yaml", tmp_path / "resources")
    report = run_doctor(project_path=base / "project.yaml", resource_cache=tmp_path / "resources")
    assert any("extra.xyz, frame 2" in check.detail for check in report.checks)
