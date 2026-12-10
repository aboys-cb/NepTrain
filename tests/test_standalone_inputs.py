"""Exercise the material directory exactly as a standalone CLI caller sees it."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from ase.build import bulk
import numpy as np
import pytest

from NepTrain.cli.cli import main
from NepTrain.scientific.xyz import write_extxyz


def test_label_discovers_abacus_and_uses_cli_resource_choices(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    frame = bulk("Cu", "fcc", a=3.6)
    write_extxyz("seed.xyz", [frame])
    Path("INPUT").write_text("INPUT_PARAMETERS\nbasis_type lcao\n")
    pot = Path("pot")
    pot.mkdir()
    for name in ("Cu-a.upf", "Cu-b.upf"):
        (pot / name).write_text('<PP_HEADER element="Cu"/>\n')
    (pot / "Cu.orb").write_text("Element Cu\n")
    args = ["label", "seed.xyz", "--resources", "pot"]
    assert main(args) == 2
    assert "--resource Cu=Cu-a.upf" in capsys.readouterr().err
    Path("INCAR").write_text("ENCUT = 500\n")
    assert main(args) == 2
    assert "--backend" in capsys.readouterr().err

    def label(**kwargs):
        assert kwargs["backend"] == "abacus" and kwargs["input_file"] == tmp_path / "INPUT"
        record = json.loads(kwargs["manifest_file"].read_text())["elements"]["Cu"]
        assert record["pseudopotential"]["path"] == "Cu-b.upf"
        assert record["orbital"]["path"] == "Cu.orb"
        return SimpleNamespace(output_file=write_extxyz(kwargs["output_file"], [frame]), frames=[frame])

    monkeypatch.setattr("NepTrain.manual.runner.dispatch_label", label)
    assert main([*args, "--backend", "abacus", "--resource", "Cu=Cu-b.upf", "--resource", "Cu=Cu.orb"]) == 0


def test_train_generates_only_implicit_ordinary_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = bulk("Al", "fcc", a=4.05)
    write_extxyz("train.xyz", [frame])
    write_extxyz("test.xyz", [bulk("Cu", "fcc", a=3.6)])

    def stop_at_backend(**kwargs):
        assert kwargs["config_file"] == tmp_path / "nep.in"
        raise StopIteration

    monkeypatch.setattr("NepTrain.manual.runner.dispatch_train", stop_at_backend)
    with pytest.raises(StopIteration):
        main(["train", "train.xyz", "--backend", "gpumd", "--test", "test.xyz"])
    assert "type 2 Al Cu" in Path("nep.in").read_text()
    Path("nep.in").write_text("custom training input\n")
    with pytest.raises(StopIteration):
        main(["train", "train.xyz"])
    assert Path("nep.in").read_text() == "custom training input\n"
    Path("nep.in").unlink()
    frame.set_array("spin", np.ones((len(frame), 3)))
    write_extxyz("spin.xyz", [frame])
    assert main(["train", "spin.xyz"]) == 2
    assert not Path("nep.in").exists()


def test_actionable_md_and_select_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_extxyz("start.xyz", [bulk("Cu", "fcc", a=3.6)])
    for argv, hint in [
        (["md", "start.xyz"], "--model PATH"),
        (["select", "absent.xyz"], "neptrain md"),
        (["select", "start.xyz", "--nep", "missing.txt"], "--nep PATH"),
        (["select", "start.xyz", "--base", "missing.xyz"], "--base PATH"),
    ]:
        assert main([*argv, "--json"]) == 2
        assert hint in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setitem(sys.modules, "dscribe.descriptors", None)
    assert main(["select", "start.xyz"]) == 2
    error = capsys.readouterr().err
    assert "NepTrain[soap]" in error and "--nep" in error


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_gpumd_tspin_init_and_standalone_render_same_input(tmp_path, monkeypatch, ensemble):
    from NepTrain.backends.md.gpumd_io import RunInput
    from NepTrain.workflow.template import init_project

    monkeypatch.chdir(tmp_path)
    frame = bulk("Fe", "bcc", a=2.87, cubic=True)
    frame.set_array("spin", np.ones((len(frame), 3)))
    write_extxyz("spin.xyz", [frame])
    Path("nep.txt").write_text("spin model fixture")
    init_project("local", tmp_path / "Fe", md_backend="gpumd", spin=True, ensemble=ensemble)
    pressure = 1.5 if ensemble == "npt" else 0.0
    run = RunInput("nep.txt")
    run.read_run(tmp_path / "Fe/gpumd.in")
    run.configure(temperature=400.0, pressure=pressure, steps=40, timestep_fs=1.0, seed=24)
    run.write_run("expected.in")
    expected = Path("expected.in").read_text()
    thermostat = "nvt_tspin 400.0 400.0 100" if ensemble == "nvt" else "npt_tspin temp 400.0 400.0 iso 1.5 1.5 tperiod 100 pperiod 1000"
    assert f"ensemble {thermostat} mass_factor 0.001 seed 24" in expected
    assert "time_step 0.1" in expected and "force spin mforce" in expected

    def check_input(self, atoms, directory):
        self.write_run("actual.in")
        assert Path("actual.in").read_text() == expected
        raise StopIteration

    monkeypatch.setattr(RunInput, "calculate", check_input)
    with pytest.raises(StopIteration):
        main(["md", "spin.xyz", "--backend", "gpumd", "--spin", "--ensemble", ensemble,
              "--pressure-gpa", str(pressure), "--temperature", "400", "--steps", "40", "--seed", "23"])


def test_explicit_ensemble_switches_project_default_and_protects_custom_input(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["workflow", "init", "--profile", "local", "--md-backend", "gpumd", "--ensemble"]
    assert main([*args, "nvt"]) == 0
    source = Path("gpumd.in")
    original = source.read_text()
    write_extxyz("a.xyz", bulk("Al", "fcc", a=4.05))
    Path("nep.txt").write_text("model fixture")
    inputs = []

    def capture(self, atoms, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.write_run(directory / "run.in")
        inputs.append((directory / "run.in").read_text())
        raise StopIteration

    from NepTrain.backends.md.gpumd_io import RunInput
    monkeypatch.setattr(RunInput, "calculate", capture)
    md = ["md", "a.xyz", "--project", "project.yaml", "--ensemble", "npt"]
    with pytest.raises(StopIteration):
        main(md)
    assert "ensemble npt_scr" in inputs[0] and source.read_text() == original
    source.write_text(original + "# custom\n")
    assert main(md) == 2 and "uses nvt" in capsys.readouterr().err
    before = Path("project.yaml").read_bytes()
    assert main([*args, "npt", "--force"]) == 2
    assert Path("project.yaml").read_bytes() == before
    source.write_text(original)
    assert main([*args, "npt", "--force"]) == 0
    assert "ensemble npt_scr" in source.read_text()
    assert main(["select", "a.xyz", "--novelty", "oops"]) == 2
    assert "number or 'auto'" in capsys.readouterr().err
