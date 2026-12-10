"""Unified, consistent CLI entry point for NepTrain."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from NepTrain import NepTrainError, __version__
from NepTrain.backends.md.template import manual_template
from NepTrain.config.loader import load_project_config
from NepTrain.config.schema import DEFAULT_MAX_CONCURRENT, MATURITY_STAGES, ExecutionTarget, ProjectConfig, TrainingConfig, validated_poll_interval
from NepTrain.manual.runner import (
    cancel_manual_operation,
    inspect_manual_operation,
    manual_operation_logs,
    retry_manual_operation,
    run_manual_label,
    run_manual_md,
    run_manual_train,
    run_manual_worker,
    wait_manual_operation,
)
from NepTrain.scientific.perturb import perturb
from NepTrain.scientific.select import select_from_files
from NepTrain.scientific.spin import migrate_spin_dataset
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.daemon import run_controller_foreground
from NepTrain.workflow.lifecycle import (
    accept_workflow_candidate,
    extend_workflow,
    mute_workflow_scenario,
    restart_workflow,
    resume_workflow,
    start_workflow,
    stop_workflow,
)
from NepTrain.workflow.smoke import run_workflow_smoke
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.status import inspect_workflow_status
from NepTrain.workflow.template import init_project
from NepTrain.workflow.material import pending_inputs
from NepTrain.workflow.workspace import WorkflowWorkspace
from .doctor import run_doctor
from .render import format_error, format_output
from .resources import pin_abacus_resources, pin_vasp_resources


class _JsonAwareParser(argparse.ArgumentParser):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:
        if "--json" in sys.argv:
            print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
            raise SystemExit(2)
        super().error(message)


def _emit(payload: Any, *, as_json: bool, kind: str | None = None) -> None:
    print(format_output(payload, kind=kind, as_json=as_json, stream=sys.stdout))


def _resolve_target(cfg: ProjectConfig | None, stage: str, name: str | None = None,
                    route_id: str | None = None) -> ExecutionTarget | None:
    if name:
        if cfg is None or name not in cfg.execution.targets:
            raise NepTrainError(f"unknown target {name!r}; select a target from --project")
        return cfg.execution.targets[name]
    return cfg.execution.target_for_stage(stage, route_id=route_id) if cfg else None


def _sampling_route(cfg: ProjectConfig | None, name: str | None):
    if cfg:
        routes = cfg.sampling.routes
        if len(routes) == 1 and name is None:
            return routes[0]
        for route in routes:
            if route.id == name:
                return route
        raise NepTrainError("select --route from: " + ", ".join(r.id for r in routes))
    if name:
        raise NepTrainError("--route requires --project")
    return None


def _label_backend(backend, input_file):
    if backend:
        return backend
    if input_file:
        return "abacus" if Path(input_file).name == "INPUT" else "vasp"
    if Path("INPUT").is_file():
        if Path("INCAR").is_file():
            raise NepTrainError("Found INCAR and INPUT. Select --backend vasp or --backend abacus.")
        return "abacus"
    return "vasp"


def _label_resources(values, backend, inherited):
    from ase.data import atomic_numbers

    choices = dict(inherited or {})
    seen = set()
    for value in values:
        element, sep, path = value.partition("=")
        if not sep or element not in atomic_numbers or not path or Path(path).is_absolute() or ".." in Path(path).parts:
            raise NepTrainError("Use --resource ELEMENT=relative/path under --resources.")
        if backend == "vasp":
            kind = "POTCAR"
            choices[element] = path
        elif backend == "abacus":
            kind = {".upf": "pseudopotential", ".orb": "orbital"}.get(Path(path).suffix.lower())
            if not kind:
                raise NepTrainError("For ABACUS, select a .upf or .orb file with --resource ELEMENT=path.")
            choices[element] = {**choices.get(element, {}), kind: path}
        else:
            raise NepTrainError("--resource applies to VASP or ABACUS labeling.")
        if (element, kind) in seen:
            raise NepTrainError(f"Multiple --resource choices for {element} {kind}; select one.")
        seen.add((element, kind))
    return choices or None


def _build_parser() -> argparse.ArgumentParser:
    parser = _JsonAwareParser(
        prog="neptrain",
        description="Composable NEP training, MD, structure labeling, selection, and active-learning workflows.",
    )
    parser.add_argument("-v", "--version", action="version", version=f"NepTrain {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- smoke ----
    p_smoke = sub.add_parser("smoke", help="Run deterministic Layout v5 workflow smoke verification")
    p_smoke.add_argument("--iterations", type=int, default=0)
    p_smoke.add_argument("--max-selected", type=int, default=8)
    p_smoke.add_argument("--force", action="store_true")
    p_smoke.add_argument("--seed", type=int, default=20260721)
    p_smoke.add_argument("--profile", choices=("ordinary", "spin", "recovery"), default="ordinary", help="Smoke profile (ordinary)")
    p_smoke.add_argument("--workflow", action="store_true", help="Run full active-learning workflow smoke")
    p_smoke.add_argument("-o", "--output", default=None, help="Directory for smoke workspace")
    p_smoke.add_argument("--json", action="store_true", help="Emit JSON output")

    # ---- doctor ----
    p_doc = sub.add_parser("doctor", help="Validate project configuration and runtime dependencies")
    p_doc.add_argument("--training-backend", choices=("torchnep", "gpumd"))
    p_doc.add_argument("--md-backend", choices=("gpumd", "lammps"))
    p_doc.add_argument("--inference-backend", choices=("auto", "cpu", "cuda"))
    p_doc.add_argument("--lmp", default="lmp")
    p_doc.add_argument("--mpiexec", default="mpirun")
    p_doc.add_argument("--mpi-ranks", type=int, default=1)
    p_doc.add_argument("--model")
    p_doc.add_argument("--structure")
    p_doc.add_argument("--project", default=None, help="Path to project.yaml")
    p_doc.add_argument(
        "--check-notifications",
        action="store_true",
        help="Send a live test Feishu card when notifications are configured",
    )
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    # ---- resources ----
    p_res = sub.add_parser("resources", help="Manage DFT pseudopotential and orbital manifests")
    res_sub = p_res.add_subparsers(dest="resources_command", required=True)
    p_pin = res_sub.add_parser("pin", help="Scan POTCAR/UPF root and generate resource manifest JSON")
    p_pin.add_argument("--backend", choices=("vasp", "abacus"), required=True)
    p_pin.add_argument("--root", required=True, help="Root directory containing POTCARs or UPF/ORB files")
    p_pin.add_argument("--elements", nargs="*", default=(), help="Explicit chemical elements to pin")
    p_pin.add_argument("--structures", nargs="*", default=(), help="Structure files/dirs to scan for elements")
    p_pin.add_argument("-o", "--output", required=True, help="Output manifest JSON file path")
    p_pin.add_argument("--release", default="local", help="Release tag stored in manifest")
    p_pin.add_argument("--family", default="PAW_PBE", help="VASP PAW family label")
    p_pin.add_argument("--json", action="store_true")

    # ---- workflow ----
    p_wf = sub.add_parser("workflow", help="Manage Layout v5 active-learning workflows")
    wf_sub = p_wf.add_subparsers(dest="workflow_command", required=True)

    p_init = wf_sub.add_parser("init", help="Create a starter project.yaml and templates")
    p_init.add_argument("--profile", choices=("local", "slurm"), default="slurm")
    p_init.add_argument(
        "--training-backend",
        choices=("torchnep", "gpumd"),
        default="torchnep",
        help="Train with TorchNEP (default) or the GPUMD nep executable",
    )
    p_init.add_argument("--md-backend", choices=("lammps", "gpumd"), default="lammps")
    p_init.add_argument("--ensemble", choices=("npt", "nvt"), help="MD ensemble for the generated template (default: npt)")
    p_init.add_argument("--spin", action="store_true")
    p_init.add_argument(
        "--labeling-backend",
        "--dft-backend",
        dest="labeling_backend",
        choices=("vasp", "abacus", "mace", "deepmd", "tace"),
        default="vasp",
    )
    p_init.add_argument("-d", "--directory", default=".", help="Create the project in this directory (default: current directory)")
    p_init.add_argument("--from", dest="source", metavar="PROJECT", help="Reuse a project for a new material")
    p_init.add_argument("--force", action="store_true")
    p_init.add_argument("--json", action="store_true")

    p_run = wf_sub.add_parser("run", help="Prepare and start a workflow")
    p_run.add_argument("target", help="Path to project.yaml or prepared workflow directory")
    p_run.add_argument("-o", "--output", default=None, help="Output workflow directory")
    p_run.add_argument("--initial-training")
    p_run.add_argument("--workflow-id")
    p_run.add_argument("--poll-interval", type=float)
    p_run.add_argument("--prepare-only", action="store_true")
    p_run.add_argument("--foreground", action="store_true")
    p_run.add_argument("--json", action="store_true")

    p_st = wf_sub.add_parser("status", help="Inspect read-only workflow status")
    p_st.add_argument("workflow_dir")
    p_st.add_argument("--verify", action="store_true")
    p_st.add_argument("--details", action="store_true")
    p_st.add_argument("--jobs", action="store_true", help="Show up to 12 cached task details (all tasks with --json)")
    p_st.add_argument("--json", action="store_true")

    p_resm = wf_sub.add_parser("resume", help="Adopt project.yaml edits and resume workflow")
    p_resm.add_argument("workflow_dir")
    p_resm.add_argument("--release-scenario", action="append", default=[])
    p_resm.add_argument("--poll-interval", type=float)
    p_resm.add_argument("--foreground", action="store_true")
    p_resm.add_argument("--allow-protocol-change", action="store_true")
    p_resm.add_argument("--json", action="store_true")

    p_acc = wf_sub.add_parser(
        "accept",
        help="Manually activate a paused/rolled-back candidate model in place and continue",
    )
    p_acc.add_argument("workflow_dir")
    p_acc.add_argument("--note", default="accepted manually by user")
    p_acc.add_argument("--no-resume", action="store_true")
    p_acc.add_argument("--foreground", action="store_true")
    p_acc.add_argument("--json", action="store_true")

    p_mute = wf_sub.add_parser("mute-scenario", help="Mute a repeatedly failing scenario in place")
    p_mute.add_argument("workflow_dir")
    p_mute.add_argument("scenario_id")
    p_mute.add_argument("--note", default="")
    p_mute.add_argument("--json", action="store_true")

    p_rst = wf_sub.add_parser("restart", help="Rewind to a stage and rerun with updated project.yaml")
    p_rst.add_argument("workflow_dir")
    p_rst.add_argument(
        "--from",
        dest="from_stage",
        choices=("train", "explore", "select", "label", "evaluate", "dataset"),
        required=True,
    )
    p_rst.add_argument("--force", action="store_true", help="Isolate a new attempt even if a cancellation is unconfirmed")
    p_rst.add_argument("--tasks", choices=("failed", "all"), default="failed")
    p_rst.add_argument("--generation", type=int, default=None)
    p_rst.add_argument("--poll-interval", type=float)
    p_rst.add_argument("--dry-run", action="store_true")
    p_rst.add_argument("--foreground", action="store_true")
    p_rst.add_argument("--allow-protocol-change", action="store_true")
    p_rst.add_argument("--json", action="store_true")

    p_ext = wf_sub.add_parser("extend", help="Increase generation budget (preserves YAML comments)")
    p_ext.add_argument("workflow_dir")
    p_ext.add_argument("generations", type=int)
    p_ext.add_argument("--json", action="store_true")

    p_stp = wf_sub.add_parser("stop", help="Stop a running workflow controller cleanly")
    p_stp.add_argument("workflow_dir")
    p_stp.add_argument("--keep-jobs", action="store_true", help="Keep submitted Slurm/SSH jobs running")
    p_stp.add_argument("--grace-seconds", type=float, default=30.0)
    p_stp.add_argument("--json", action="store_true")

    # ---- train ----
    p_tr = sub.add_parser("train", help="Train a standalone NEP model")
    p_tr.add_argument("train_file")
    p_tr.add_argument("--backend", choices=("torchnep", "gpumd"), default=None)
    p_tr.add_argument("--config", help="Training input (default: ./nep.in, generated for ordinary standalone training if missing)")
    p_tr.add_argument("-o", "--output", default="./nep.txt", help="Output nep.txt path")
    p_tr.add_argument("--device", default=None)
    p_tr.add_argument("--torch-backend", default=None)
    p_tr.add_argument("--precision", default=None)
    p_tr.add_argument("--test-file", "--test", default=None)
    p_tr.add_argument("--response-file", default=None)
    p_tr.add_argument("--restart-file", "--restart", default=None)
    p_tr.add_argument("--seed", type=int, default=None)
    p_tr.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--target")
    p_tr.add_argument("--project", default=None)
    p_tr.add_argument("--workdir", default=None)
    p_tr.add_argument("--wait", action="store_true")
    p_tr.add_argument("--poll-interval", type=float, default=5.0)
    p_tr.add_argument("--force", action="store_true")
    p_tr.add_argument("--json", action="store_true")

    # ---- md ----
    p_md = sub.add_parser("md", help="Run standalone MD sampling")
    p_md.add_argument("structures", help="Starting structures: XYZ, POSCAR, or directory")
    p_md.add_argument("--backend", choices=("lammps", "gpumd"), default=None)
    p_md.add_argument("--model", default="./nep.txt")
    p_md.add_argument("--temperature", type=float, nargs="+", default=None)
    pressure = p_md.add_mutually_exclusive_group()
    pressure.add_argument("--pressure", type=float, help="Backend-native pressure (bar for LAMMPS, GPa for GPUMD)")
    pressure.add_argument(
        "--pressure-gpa",
        dest="pressure_gpa",
        type=float,
        default=None,
        help="Target pressure in GPa (automatically converted to bar for LAMMPS)",
    )
    p_md.add_argument(
        "--ensemble",
        choices=("nvt", "npt", "nve"),
        default=None,
        help="MD ensemble (defaults to npt when --pressure-gpa != 0, else nvt)",
    )
    p_md.add_argument("--steps", type=int, default=None)
    p_md.add_argument("--timestep", type=float, help="MD step in ps (built-in GPUMD TSPIN: 0.0001, otherwise: 0.001)")
    p_md.add_argument("--spin", action=argparse.BooleanOptionalAction, default=None)
    p_md.add_argument("--route")
    p_md.add_argument("--target")
    p_md.add_argument("--maturity", choices=MATURITY_STAGES, default=MATURITY_STAGES[0])
    p_md.add_argument("--inference-backend", choices=("auto", "cpu", "cuda"))
    p_md.add_argument("--seed", type=int)
    p_md.add_argument("--spin-temperature", type=float)
    p_md.add_argument("--mpi-ranks", type=int)
    p_md.add_argument("--lmp")
    p_md.add_argument("--mpiexec")
    p_md.add_argument("--pre-failure-frames", type=int)
    p_md.add_argument("--bad-tail-frames", type=int)
    p_md.add_argument("--template", default=None)
    p_md.add_argument("-o", "--output", default="./trajectory.xyz")
    p_md.add_argument("--project", default=None)
    p_md.add_argument("--max-concurrent", type=int, default=DEFAULT_MAX_CONCURRENT,
                      help="Optional Slurm array concurrency limit (default: scheduler decides)")
    p_md.add_argument("--workdir", default=None)
    p_md.add_argument("--wait", action="store_true")
    p_md.add_argument("--poll-interval", type=float, default=5.0)
    p_md.add_argument("--force", action="store_true")
    p_md.add_argument("--json", action="store_true")

    # ---- select ----
    p_sel = sub.add_parser("select", help="Select diverse representative structures via FPS")
    p_sel.add_argument("candidates", nargs="+", help="Candidate structure files or directories, e.g. trajectory.xyz from neptrain md")
    p_sel.add_argument("--base", "-base", default=None, help="Existing training dataset to exclude/warm-start")
    p_sel.add_argument("--nep", "-nep", default=None, help="NEP model file (uses SOAP if omitted)")
    p_sel.add_argument("--max-selected", "-max", type=int, default=20)
    p_sel.add_argument("--novelty", "--min-novelty", "--min-distance", "--min_distance", "-d", default="0.01")
    p_sel.add_argument("--reduction", "--descriptor-reduction", choices=("global_mean", "elementwise_mean_std"), default="global_mean")
    p_sel.add_argument("--min-distance-factor", type=float, default=0.6)
    p_sel.add_argument("--filter", "-f", type=float, nargs="?", const=0.6)
    p_sel.add_argument("--rejected-out")
    p_sel.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p_sel.add_argument("--r-cut", "--r_cut", "-r", type=float, default=6.0)
    p_sel.add_argument("--n-max", "--n_max", "-n", type=int, default=8)
    p_sel.add_argument("--l-max", "--l_max", "-l", type=int, default=6)
    p_sel.add_argument("--filter-unreasonable", action="store_true")
    p_sel.add_argument("-o", "--output", "--out", dest="output", default="./selected.xyz")
    p_sel.add_argument("--report", default=None)
    p_sel.add_argument("--force", action="store_true")
    p_sel.add_argument("--json", action="store_true")

    # ---- label ----
    p_lb = sub.add_parser("label", aliases=["dft"], help="Label structures with VASP, ABACUS, or teacher models")
    p_lb.add_argument("structures")
    p_lb.add_argument(
        "--backend",
        choices=("vasp", "abacus", "mace", "deepmd", "tace", "model", "toy"),
        default=None,
    )
    p_lb.add_argument("--input-file", help="DFT input (standalone default: INCAR for VASP, INPUT for ABACUS)")
    p_lb.add_argument("--resource", action="append", default=[], metavar="ELEMENT=PATH",
                      help="Select a file under --resources, e.g. Cu=Cu/POTCAR. Repeat for other files.")
    p_lb.add_argument("--resources", default=None)
    p_lb.add_argument("--manifest", "--potcar-manifest", "--resource-manifest", dest="manifest", default=None)
    p_lb.add_argument("--model-path", "--model", default=None)
    p_lb.add_argument("--runner", default=None, help="External model-labeling runner command (required for --backend model)")
    p_lb.add_argument("--constrained-elements", nargs="*", default=None)
    p_lb.add_argument("-o", "--output", default="./labeled.xyz")
    p_lb.add_argument("--model-name")
    p_lb.add_argument("--target")
    p_lb.add_argument("--teacher-profile", choices=("spin", "ordinary"))
    p_lb.add_argument("--device")
    p_lb.add_argument("--precision")
    p_lb.add_argument("--cpus", type=int)
    p_lb.add_argument("--gamma", action=argparse.BooleanOptionalAction, default=None)
    mesh = p_lb.add_mutually_exclusive_group()
    mesh.add_argument("--ka", type=int, nargs="+")
    mesh.add_argument("--kspacing", type=float)
    p_lb.add_argument("--project", default=None)
    p_lb.add_argument("--structures-per-job", type=int, help="Structures per Slurm labeling task")
    p_lb.add_argument("--max-concurrent", type=int, help="Optional Slurm array concurrency limit (default: project setting or scheduler decides)")
    p_lb.add_argument("--workdir", default=None)
    p_lb.add_argument("--wait", action="store_true")
    p_lb.add_argument("--poll-interval", type=float, default=5.0)
    p_lb.add_argument("--force", action="store_true")
    p_lb.add_argument("--json", action="store_true")

    # ---- perturb ----
    p_pt = sub.add_parser("perturb", help="Generate deterministically perturbed structures")
    p_pt.add_argument("structures")
    p_pt.add_argument("--append", "-a", action="store_true")
    p_pt.add_argument("-n", "--num", type=int, default=20)
    p_pt.add_argument("--cell-pert-fraction", "--cell-perturbation", "--cell", "-c", type=float, default=0.03)
    p_pt.add_argument("--max-displacement", "--distance", "-d", type=float, default=0.1)
    p_pt.add_argument("--seed", type=int, default=42)
    p_pt.add_argument("-o", "--output", "--out", dest="output", default="./perturb.xyz")
    p_pt.add_argument("--force", action="store_true")
    p_pt.add_argument("--json", action="store_true")

    # ---- task ----
    p_tsk = sub.add_parser("task", help="Inspect, wait on, or cancel async standalone tasks")
    tsk_sub = p_tsk.add_subparsers(dest="task_command", required=True)
    for name in ("status", "wait", "logs", "cancel", "retry"):
        pt = tsk_sub.add_parser(name)
        pt.add_argument("workdir")
        if name == "wait":
            pt.add_argument("--poll-interval", type=float, default=5.0)
        pt.add_argument("--json", action="store_true")

    # ---- data ----
    p_data = sub.add_parser("data", help="Dataset migration utilities")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    p_ms = data_sub.add_parser("migrate-spin", help="Normalize legacy spin datasets")
    p_ms.add_argument("source")
    p_ms.add_argument("destination", nargs="?")
    p_ms.add_argument("-o", "--output")
    p_ms.add_argument("--force", action="store_true")
    p_ms.add_argument("--json", action="store_true")

    # ---- hidden internal workers ----
    p_wc = sub.add_parser("workflow-controller", help=argparse.SUPPRESS)
    p_wc.add_argument("workflow_dir")
    p_wc.add_argument("--poll-interval", type=float)
    p_wc.add_argument("--start-event", choices=("resumed", "restarted", "recovered"))

    p_sw = sub.add_parser("stage-worker", help=argparse.SUPPRESS)
    p_sw.add_argument("bundle_dir")

    p_mw = sub.add_parser("manual-worker", help=argparse.SUPPRESS)
    p_mw.add_argument("bundle_dir")

    p_mod = sub.add_parser("model-worker", help=argparse.SUPPRESS)
    p_mod.add_argument("backend", choices=("mace", "deepmd", "tace"))
    p_mod.add_argument("--model", required=True)
    p_mod.add_argument("--input", required=True)
    p_mod.add_argument("--output", required=True)
    p_mod.add_argument("--device", default="auto")
    p_mod.add_argument("--precision", default="float32")
    p_mod.add_argument("--head", default=None)
    p_mod.add_argument("--fidelity-index", type=int, default=None)

    return parser


def _v4_command(argv: Sequence[str]) -> bool:
    """Identify existing on-disk protocols before interpreting version-specific options."""
    if not argv:
        return False
    if argv[:2] == ["workflow", "init"]:
        return False
    if argv[0] in {"controller", "stage-verify", "stage-verify-many"}:
        return True
    if argv[0] == "manual-worker":
        return len(argv) == 3
    if argv[0] in {"workflow", "task"} and len(argv) >= 3:
        for raw in argv[2:]:
            if raw.startswith("-"):
                continue
            target = Path(raw).expanduser()
            if argv[0] == "workflow":
                if target.name == "manifest.json" and target.parent.name == ".neptrain":
                    target = target.parent.parent
                elif target.is_file():
                    target = target.parent
                marker = target / ".neptrain/layout.json"
                if marker.is_file():
                    return json.loads(marker.read_text()).get("version") == 4
            else:
                marker = target / "operation.json"
                if marker.is_file():
                    return str(json.loads(marker.read_text()).get("protocol", "")).startswith("neptrain.manual-operation.")
    if argv[0] == "stage-worker" and len(argv) >= 2:
        marker = Path(argv[1]) / "task.json"
        return marker.is_file() and json.loads(marker.read_text()).get("protocol") == "neptrain.stage-task.v3"
    return False


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _v4_command(argv):
        from .v4.cli import main as v4_main
        return v4_main(argv) or 0
    parser = _build_parser()
    try:
        import argcomplete
    except ImportError:
        pass
    else:
        argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "smoke":
            if args.workflow or args.profile != "ordinary" or args.iterations or any(
                flag in argv for flag in ("--seed", "--max-selected", "--force")
            ):
                from .v4.cli import run_smoke_command
                args.output = args.output or "./outputs/smoke"
                run_smoke_command(args)
                return 0
            res = run_workflow_smoke(args.output)
            _emit(res, as_json=as_json, kind="smoke")
            return 0 if res["ok"] else 1

        if args.command == "doctor":
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(prefix="neptrain-doctor-") as cache:
                rep = run_doctor(project_path=args.project, check_notifications=args.check_notifications,
                                 resource_cache=cache)
                config = rep.resolved_project
                if args.project or args.model or args.structure or any(
                    flag in argv for flag in ("--training-backend", "--md-backend", "--inference-backend",
                                              "--mpi-ranks", "--lmp", "--mpiexec")
                ):
                    from .v4.doctor import run_doctor as probe_scientific_backends
                    from contextlib import redirect_stdout
                    from io import StringIO
                    from .doctor import DoctorCheck
                    stream = StringIO()
                    ok = True
                    with redirect_stdout(stream):
                        try:
                            probe_scientific_backends(args, project_config=(config.to_dict() if config else None))
                        except SystemExit as exc:
                            ok = False
                            print(str(exc))
                    rep = type(rep)(ok=rep.ok and ok, checks=[*rep.checks, DoctorCheck(
                        "backend-probes", "ok" if ok else "error", stream.getvalue().strip()
                    )])
            _emit(rep.to_dict(), as_json=as_json, kind="doctor")
            return 0 if rep.ok else 1

        if args.command == "resources" and args.resources_command == "pin":
            if args.backend == "vasp":
                res = pin_vasp_resources(
                    args.root,
                    output_path=args.output,
                    elements=args.elements,
                    structures=args.structures,
                    family=args.family,
                    release=args.release,
                )
            else:
                res = pin_abacus_resources(
                    args.root,
                    output_path=args.output,
                    elements=args.elements,
                    structures=args.structures,
                    release=args.release,
                )
            _emit(res, as_json=as_json, kind="resources_pin")
            return 0

        if args.command == "workflow":
            wc = args.workflow_command
            if wc == "init":
                if args.source and any(arg.split("=", 1)[0] in {"--profile", "--spin", "--training-backend", "--md-backend", "--ensemble",
                                                                "--labeling-backend", "--dft-backend"} for arg in argv):
                    raise NepTrainError("--from inherits backend, ensemble and cluster settings; edit the new project to override them")
                proj = init_project(
                    args.profile,
                    args.directory,
                    training_backend=args.training_backend,
                    md_backend=args.md_backend,
                    ensemble=args.ensemble,
                    spin=args.spin,
                    labeling_backend=args.labeling_backend,
                    source=args.source,
                    force=args.force,
                )
                cfg = load_project_config(proj)
                hints = pending_inputs(cfg, proj)
                if args.source:
                    partitions = ", ".join(f"{t.name}={t.partition}" for t in cfg.execution.targets.values() if t.partition)
                    hints.insert(0, f"Inherited from {Path(args.source).resolve()} "
                                    f"(partitions: {partitions or 'local'}, selection budget: {cfg.sampling.selection.max_selected}).")
                _emit({"ok": True, "project": str(proj), "pending_inputs": hints},
                      as_json=as_json, kind="workflow_init")
                return 0
            if wc == "run":
                def show_plan(prepared):
                    payload = {**prepared.to_dict(), "action": "plan"}
                    print(format_output(payload, kind="workflow_lifecycle", as_json=False, stream=sys.stdout), flush=True)

                res = start_workflow(
                    args.target,
                    output_dir=args.output,
                    prepare_only=args.prepare_only, initial_training=args.initial_training,
                    workflow_id=args.workflow_id, poll_interval=args.poll_interval,
                    foreground=args.foreground,
                    on_prepared=None if as_json else show_plan,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "status":
                rep = inspect_workflow_status(args.workflow_dir, include_jobs=args.jobs or args.details, details=args.details, verify=args.verify)
                _emit(rep.to_dict(), as_json=as_json, kind="workflow_status")
                return int(bool(rep.verification_errors))
            if wc == "resume":
                res = resume_workflow(
                    args.workflow_dir, poll_interval=args.poll_interval, release_scenarios=tuple(args.release_scenario),
                    foreground=args.foreground,
                    allow_protocol_change=args.allow_protocol_change,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "accept":
                res = accept_workflow_candidate(
                    args.workflow_dir,
                    note=args.note,
                    resume=not args.no_resume,
                    foreground=args.foreground,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "mute-scenario":
                res = mute_workflow_scenario(
                    args.workflow_dir, args.scenario_id, note=args.note
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "restart":
                res = restart_workflow(
                    args.workflow_dir,
                    from_stage=args.from_stage,
                    tasks=args.tasks, poll_interval=args.poll_interval,
                    force=args.force,
                    generation=args.generation,
                    dry_run=args.dry_run,
                    foreground=args.foreground,
                    allow_protocol_change=args.allow_protocol_change,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "extend":
                res = extend_workflow(args.workflow_dir, args.generations)
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "stop":
                res = stop_workflow(
                    args.workflow_dir,
                    cancel_jobs=not args.keep_jobs,
                    grace_seconds=args.grace_seconds,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0

        if args.command == "train":
            validated_poll_interval(args.poll_interval)
            cfg = load_project_config(args.project, resolve_paths=True) if args.project else None
            training = cfg.training if cfg else TrainingConfig()
            res = run_manual_train(
                args.train_file,
                config_file=args.config or (training.config_path if cfg else None),
                output_path=args.output,
                backend=args.backend or training.backend,
                device=args.device or training.device,
                torch_backend=args.torch_backend or training.torch_backend,
                precision=args.precision or training.precision,
                test_file=args.test_file or training.test_path,
                response_file=args.response_file or training.response_path,
                restart_file=args.restart_file,
                use_compile=training.use_compile if args.use_compile is None else args.use_compile,
                seed=args.seed if args.seed is not None else (training.seed if training.seed is not None else (cfg.workflow.seed if cfg else 20260723)),
                force=args.force,
                target=_resolve_target(cfg, "training", args.target),
                workdir=args.workdir,
                wait=args.wait,
                poll_interval=args.poll_interval,
            )
            _emit(res.to_dict(), as_json=as_json, kind="manual_task")
            return 0 if res.state in {"completed", "running"} else 1

        if args.command == "md":
            validated_poll_interval(args.poll_interval)
            cfg = load_project_config(args.project, resolve_paths=True) if args.project else None
            route = _sampling_route(cfg, args.route)
            backend = args.backend or (cfg.md.backend if cfg else "lammps")
            pressure = route.conditions.pressure_gpa if route else 0.0
            if args.pressure_gpa is not None:
                pressure = args.pressure_gpa
            elif args.pressure is not None:
                pressure = args.pressure / 10000 if backend == "lammps" else args.pressure
            pool = cfg.sampling.candidate_pool if cfg else None
            spin = args.spin if args.spin is not None else bool(cfg and cfg.md.spin)
            with manual_template(args.template, route.template_path if route else None, backend, spin, args.ensemble) as template:
                res = run_manual_md(
                    args.structures,
                    model_file=args.model,
                    output_path=args.output,
                    backend=backend,
                    temperatures=args.temperature or (route.conditions.temperature_path if route else [300.0]),
                    pressure_gpa=pressure,
                    ensemble=args.ensemble,
                    steps=args.steps if args.steps is not None else (route.progression["steps"][args.maturity] if route else 10000),
                    timestep=args.timestep,
                    spin=spin,
                    spin_temperature=args.spin_temperature,
                    inference_backend=args.inference_backend or (cfg.md.inference_backend if cfg else "auto"),
                    seed=args.seed if args.seed is not None else (cfg.workflow.seed if cfg else 20260721),
                    lmp_command=args.lmp, mpiexec=args.mpiexec, mpi_ranks=args.mpi_ranks,
                    pre_failure_frames=args.pre_failure_frames if args.pre_failure_frames is not None else (pool.pre_failure_frames if pool else 8),
                    bad_tail_frames=args.bad_tail_frames if args.bad_tail_frames is not None else (pool.bad_tail_frames if pool else 2),
                    health=asdict(pool.health) if pool else None,
                    template_path=template,
                    force=args.force,
                    target=_resolve_target(cfg, "sampling", args.target, route.id if route else None),
                    max_concurrent=args.max_concurrent,
                    workdir=args.workdir,
                    wait=args.wait,
                    poll_interval=args.poll_interval,
                )
            _emit(res.to_dict(), as_json=as_json, kind="manual_task")
            return 0 if res.state in {"completed", "running"} else 1

        if args.command == "select":
            try:
                nov = "auto" if args.novelty == "auto" else float(args.novelty)
            except ValueError as error:
                raise NepTrainError("--novelty expects a number or 'auto'.") from error
            res = select_from_files(
                args.candidates,
                base_path=args.base,
                output_path=args.output,
                nep_model=args.nep,
                max_selected=args.max_selected,
                novelty=nov,
                reduction=args.reduction,
                filter_unreasonable=args.filter_unreasonable or args.filter is not None,
                rejected_out=args.rejected_out,
                inference_backend=args.backend,
                soap_kwargs={"r_cut": args.r_cut, "n_max": args.n_max, "l_max": args.l_max},
                min_distance_factor=args.filter if args.filter is not None else args.min_distance_factor,
                report_path=args.report or Path(args.output).with_suffix(".selection.json"),
                force=args.force,
            )
            _emit(res.report, as_json=as_json, kind="select")
            return 0

        if args.command in {"label", "dft"}:
            validated_poll_interval(args.poll_interval)
            proj_cfg = (
                load_project_config(args.project, resolve_paths=True)
                if args.project
                else None
            )
            target = _resolve_target(proj_cfg, "labeling", args.target)
            lb = proj_cfg.labeling if proj_cfg is not None else None
            effective_backend = _label_backend(args.backend or (lb.backend if lb else None), args.input_file)
            inherit_lb = lb is not None and (
                args.backend is None or args.backend == lb.backend
            )
            input_file = args.input_file or (lb.input_path if inherit_lb else None)
            if not proj_cfg and not input_file and effective_backend in {"vasp", "abacus"}:
                candidate = Path("INCAR" if effective_backend == "vasp" else "INPUT")
                if candidate.is_file():
                    input_file = str(candidate.resolve())
            resource_dir = (
                args.resources
                or (target.labeling_resource_path if (inherit_lb and target is not None) else None)
                or (lb.resource_path if inherit_lb else None)
            )
            manifest_file = args.manifest or (
                (lb.potcar_manifest_path or lb.resource_manifest_path)
                if inherit_lb
                else None
            )
            if args.resource and manifest_file:
                raise NepTrainError("--resource cannot override a pinned manifest; use one source for the selection.")
            kpoint_mode = lb.kpoint_mode if inherit_lb else "auto"
            kpoints = lb.kpoints if inherit_lb else None
            kspacing = lb.kspacing if inherit_lb else None
            gamma_centered = args.gamma if args.gamma is not None else bool(inherit_lb and lb.gamma_centered)
            if args.ka:
                if len(args.ka) not in {1, 3} or min(args.ka) < 1:
                    raise NepTrainError("--ka expects one or three positive integers")
                kpoint_mode, kpoints, kspacing = "kpoints", tuple(args.ka * 3 if len(args.ka) == 1 else args.ka), None
            elif args.kspacing is not None:
                kpoint_mode, kpoints, kspacing = "kspacing", None, args.kspacing
            constrained_elements = (
                tuple(args.constrained_elements)
                if args.constrained_elements is not None
                else (tuple(lb.constrained_elements) if inherit_lb else ())
            )
            hubbard = lb.hubbard if inherit_lb else None
            model_path = args.model_path or (lb.model_path if inherit_lb else None)
            model_name = args.model_name or (lb.model_name if inherit_lb else None)
            runner = args.runner or (lb.runner if inherit_lb else None)
            device = args.device or (lb.device if inherit_lb else "auto")
            precision = args.precision or (lb.precision if inherit_lb else "float32")

            res = run_manual_label(
                args.structures,
                output_path=args.output,
                backend=effective_backend,
                input_file=input_file,
                resource_dir=resource_dir,
                manifest_file=manifest_file,
                resources=_label_resources(args.resource, effective_backend, lb.resources if inherit_lb else None),
                n_cpu=args.cpus, teacher_profile=args.teacher_profile or "ordinary",
                kpoint_mode=kpoint_mode,
                kpoints=kpoints,
                kspacing=kspacing,
                gamma_centered=gamma_centered,
                constrained_elements=constrained_elements,
                hubbard=hubbard,
                model_path=model_path,
                model_name=model_name,
                runner=runner,
                device=device,
                precision=precision,
                structures_per_job=(
                    args.structures_per_job if args.structures_per_job is not None
                    else (lb.structures_per_job if lb else None)
                ),
                max_concurrent=(
                    args.max_concurrent if args.max_concurrent is not None
                    else (lb.max_concurrent if lb else DEFAULT_MAX_CONCURRENT)
                ),
                force=args.force,
                target=target,
                workdir=args.workdir,
                wait=args.wait,
                poll_interval=args.poll_interval,
            )
            _emit(res.to_dict(), as_json=as_json, kind="manual_task")
            return 0 if res.state in {"completed", "running"} else 1

        if args.command == "perturb":
            out = Path(args.output).expanduser()
            if out.exists() and not (args.force or args.append):
                raise NepTrainError(f"output already exists: {out} (pass --force to overwrite)")
            frames = perturb(
                args.structures,
                cell_perturbation=args.cell_pert_fraction,
                max_displacement=args.max_displacement,
                count=args.num,
                seed=args.seed,
                exclude_output=out,
            )
            if args.append and out.exists():
                from NepTrain.scientific.structures import read_structures
                frames = [*read_structures(out, allow_empty=True), *frames]
            write_extxyz(out, frames)
            _emit({"output": str(out), "generated_count": len(frames)}, as_json=as_json, kind="perturb")
            return 0

        if args.command == "task":
            tc = args.task_command
            if tc == "status":
                res = inspect_manual_operation(args.workdir)
                _emit(res.to_dict(), as_json=as_json, kind="manual_task")
                return 0
            if tc == "wait":
                validated_poll_interval(args.poll_interval)
                res = wait_manual_operation(args.workdir, poll_interval=args.poll_interval)
                _emit(res.to_dict(), as_json=as_json, kind="manual_task")
                return 0
            if tc == "logs":
                logs = manual_operation_logs(args.workdir)
                _emit({"logs": logs}, as_json=as_json, kind="task_logs")
                return 0
            if tc == "retry":
                res = retry_manual_operation(args.workdir)
                _emit(res.to_dict(), as_json=as_json, kind="manual_task")
                return 0
            if tc == "cancel":
                res = cancel_manual_operation(args.workdir)
                _emit(res.to_dict(), as_json=as_json, kind="manual_task")
                return 0

        if args.command == "data" and args.data_command == "migrate-spin":
            if bool(args.output) == bool(args.destination):
                raise NepTrainError("supply one migrate-spin destination")
            summary = migrate_spin_dataset(args.source, args.output or args.destination, force=args.force)
            _emit(summary, as_json=as_json)
            return 0

        if args.command == "workflow-controller":
            ws = WorkflowWorkspace.locate(args.workflow_dir)
            run_controller_foreground(ws, args.start_event, poll_interval=args.poll_interval)
            return 0

        if args.command == "stage-worker":
            return run_stage_worker(args.bundle_dir)

        if args.command == "manual-worker":
            return run_manual_worker(args.bundle_dir)

        if args.command == "model-worker":
            if args.backend == "mace":
                from NepTrain.backends.runners.mace import label_frames

                label_frames(args.model, args.input, args.output, device=args.device, precision=args.precision)
            elif args.backend == "deepmd":
                from NepTrain.backends.runners.deepmd import label_frames

                label_frames(
                    args.model, args.input, args.output, device=args.device, precision=args.precision, head=args.head
                )
            else:
                from NepTrain.backends.runners.tace import label_frames

                label_frames(
                    args.model,
                    args.input,
                    args.output,
                    device=args.device,
                    precision=args.precision,
                    fidelity_index=args.fidelity_index,
                )
            return 0

        return 2
    except (NepTrainError, OSError) as error:
        if as_json:
            print(format_error(str(error), as_json=True))
        else:
            print(format_error(str(error), as_json=False, stream=sys.stderr), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
