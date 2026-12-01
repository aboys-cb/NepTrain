import json
from collections import Counter
from copy import deepcopy

from ase import Atoms

from NepTrain.core.config import load_config, save_config
from NepTrain.core.controller import PersistentController
from NepTrain.core.dft.toy import ToyTeacher
from NepTrain.core.iteration import StageOutcome
from NepTrain.core.workflow import initial_sampling_summary, prepare_workflow
from NepTrain.core.xyz import write_extxyz
from test_controller import ImmediateExecutor
from test_dft_vasp import _request as vasp_fixture
from test_workflow import _inputs


def test_two_route_preview_matches_first_controller_wave(tmp_path):
    project, initial = _inputs(tmp_path)
    config, _ = load_config(project)
    aluminum = Atoms("Al", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)
    expanded = aluminum.copy()
    expanded.set_cell([5, 5, 5])
    write_extxyz(initial, [ToyTeacher().label(aluminum)])
    config.pop("evaluation")
    # Two occurrences of a physical start on one route produce just one set of replicas.
    write_extxyz(tmp_path / "starts.xyz", [aluminum, expanded, aluminum])
    write_extxyz(tmp_path / "single.xyz", [aluminum])
    first = config["sampling"]["routes"][0]
    first.update(id="heat", structures=["starts.xyz"])
    first["progression"]["replicas"]["smoke_passed"] = 2
    second = deepcopy(first)
    second.update(id="cool", structures=["single.xyz"])
    second["conditions"] = {"temperature_path": [700, 400], "production_temperatures": [400], "pressure": 2}
    second["progression"]["steps"]["smoke_passed"] = 20
    second["progression"]["replicas"]["smoke_passed"] = 3
    config["sampling"]["routes"].append(second)
    config["execution"]["sampling_route_targets"] = {"cool": "label"}
    config["sampling"]["selection"].update(max_selected=7, max_extra_selected=3)
    dft = vasp_fixture(tmp_path).settings
    config["labeling"] = {
        "backend": "vasp", "input_path": str(dft["input_file"]), "resource_path": str(dft["resource_dir"]),
        "potcar_manifest_path": str(dft["resource_manifest"]),
    }
    config["workflow"]["convergence"] = {"acquisition_max_rmse": {"energy_rmse": 0.01, "force_rmse": 0.1}}
    save_config(config, project)
    prep = prepare_workflow(project, initial, tmp_path / "run")

    preview = initial_sampling_summary(prep)
    assert (preview["max_selected"], preview["max_extra_selected"], preview["convergence_enabled"]) == (7, 3, True)
    waves = {
        (r["route"], r["temperature"], r["steps"], r["target"]): (r["structures"], r["replicas"], r["trajectories"])
        for r in preview["routes"]
    }
    assert waves == {("heat", 300, 10, "cpu"): (2, 2, 4), ("cool", 700, 20, "label"): (1, 3, 3)}

    launches = []
    controller = PersistentController(prep.output_dir, executor_factory=lambda target: ImmediateExecutor(target, launches))
    plan = controller.plans[0]
    _, context = controller.generation_controller.stage_context(plan, "train")
    model = context.work_dir / "model.txt"
    model.write_text("fixture")
    controller.generation_controller.commit_stage(plan, "train", StageOutcome({"model": model}, {}))
    controller.tick()
    group = json.loads(controller.workspace.controller_file.read_bytes())["current"]
    assert group["stage"] == "explore"
    scheduled = Counter((t["route_id"], t["temperature"], t["steps"], t["target"]) for t in group["tasks"])
    assert scheduled == {condition: count for condition, (_, _, count) in waves.items()}
    replicas = Counter((t["route_id"], t["replica"]) for t in group["tasks"])
    assert replicas == {("heat", 1): 2, ("heat", 2): 2, ("cool", 1): 1, ("cool", 2): 1, ("cool", 3): 1}
    assert len({t["scenario_attempt_id"] for t in group["tasks"]}) == sum(scheduled.values()) == 7
    assert Counter(launches) == {("explore", "cpu"): 4, ("explore", "label"): 3}
