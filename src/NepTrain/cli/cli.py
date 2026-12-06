"""Unified, consistent CLI entry point for NepTrain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from NepTrain import NepTrainError, __version__
from NepTrain.config.loader import load_project_config
from NepTrain.config.schema import ExecutionTarget, validated_poll_interval
from NepTrain.manual.runner import (
    cancel_manual_operation,
    inspect_manual_operation,
    manual_operation_logs,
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


def _resolve_target(project_path: str | None, stage: str) -> ExecutionTarget | None:
    if not project_path:
        return None
    cfg = load_project_config(project_path, resolve_paths=True)
    return cfg.execution.target_for_stage(stage)


def _build_parser() -> argparse.ArgumentParser:
    parser = _JsonAwareParser(
        prog="neptrain",
        description="Composable NEP training, MD, structure labeling, selection, and active-learning workflows.",
    )
    parser.add_argument("--version", action="version", version=f"NepTrain {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- smoke ----
    p_smoke = sub.add_parser("smoke", help="Run deterministic Layout v5 workflow smoke verification")
    p_smoke.add_argument("--profile", default="ordinary", help="Smoke profile (ordinary)")
    p_smoke.add_argument("--workflow", action="store_true", help="Run full active-learning workflow smoke")
    p_smoke.add_argument("-o", "--output", default=None, help="Directory for smoke workspace")
    p_smoke.add_argument("--json", action="store_true", help="Emit JSON output")

    # ---- doctor ----
    p_doc = sub.add_parser("doctor", help="Validate project configuration and runtime dependencies")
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
    p_init.add_argument("--profile", choices=("local", "slurm"), default="local")
    p_init.add_argument("--md-backend", choices=("lammps", "gpumd"), default="lammps")
    p_init.add_argument("--ensemble", choices=("npt", "nvt"), default="npt")
    p_init.add_argument("--spin", action="store_true")
    p_init.add_argument(
        "--labeling-backend",
        "--dft-backend",
        dest="labeling_backend",
        choices=("vasp", "abacus", "mace", "deepmd", "tace"),
        default="vasp",
    )
    p_init.add_argument("-d", "--directory", default=".")
    p_init.add_argument("--force", action="store_true")
    p_init.add_argument("--json", action="store_true")

    p_run = wf_sub.add_parser("run", help="Prepare and start a workflow")
    p_run.add_argument("target", help="Path to project.yaml or prepared workflow directory")
    p_run.add_argument("-o", "--output", default=None, help="Output workflow directory")
    p_run.add_argument("--prepare-only", action="store_true")
    p_run.add_argument("--foreground", action="store_true")
    p_run.add_argument("--json", action="store_true")

    p_st = wf_sub.add_parser("status", help="Inspect read-only workflow status")
    p_st.add_argument("workflow_dir")
    p_st.add_argument("--jobs", action="store_true", help="Show up to 12 cached task details (all tasks with --json)")
    p_st.add_argument("--json", action="store_true")

    p_resm = wf_sub.add_parser("resume", help="Adopt project.yaml edits and resume workflow")
    p_resm.add_argument("workflow_dir")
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
    p_rst.add_argument("--generation", type=int, default=None)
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
    p_tr.add_argument("--backend", choices=("torchnep", "gpumd"), default="torchnep")
    p_tr.add_argument("--config", required=True, help="Path to nep.in")
    p_tr.add_argument("-o", "--output", required=True, help="Output nep.txt path")
    p_tr.add_argument("--device", default="cuda")
    p_tr.add_argument("--torch-backend", default="bmm")
    p_tr.add_argument("--precision", default="float32")
    p_tr.add_argument("--test-file", default=None)
    p_tr.add_argument("--response-file", default=None)
    p_tr.add_argument("--restart-file", default=None)
    p_tr.add_argument("--seed", type=int, default=20260721)
    p_tr.add_argument("--project", default=None)
    p_tr.add_argument("--workdir", default=None)
    p_tr.add_argument("--wait", action="store_true")
    p_tr.add_argument("--poll-interval", type=float, default=5.0)
    p_tr.add_argument("--force", action="store_true")
    p_tr.add_argument("--json", action="store_true")

    # ---- md ----
    p_md = sub.add_parser("md", help="Run standalone MD sampling")
    p_md.add_argument("structures")
    p_md.add_argument("--backend", choices=("lammps", "gpumd"), default="lammps")
    p_md.add_argument("--model", required=True)
    p_md.add_argument("--temperature", type=float, nargs="+", default=[300.0])
    p_md.add_argument(
        "--pressure-gpa",
        dest="pressure_gpa",
        type=float,
        default=0.0,
        help="Target pressure in GPa (automatically converted to bar for LAMMPS)",
    )
    p_md.add_argument(
        "--ensemble",
        choices=("nvt", "npt", "nve"),
        default=None,
        help="MD ensemble (defaults to npt when --pressure-gpa != 0, else nvt)",
    )
    p_md.add_argument("--steps", type=int, default=10000)
    p_md.add_argument("--timestep", type=float, default=0.001)
    p_md.add_argument("--spin", action="store_true")
    p_md.add_argument("--template", default=None)
    p_md.add_argument("-o", "--output", required=True)
    p_md.add_argument("--project", default=None)
    p_md.add_argument("--workdir", default=None)
    p_md.add_argument("--wait", action="store_true")
    p_md.add_argument("--poll-interval", type=float, default=5.0)
    p_md.add_argument("--force", action="store_true")
    p_md.add_argument("--json", action="store_true")

    # ---- select ----
    p_sel = sub.add_parser("select", help="Select diverse representative structures via FPS")
    p_sel.add_argument("candidates")
    p_sel.add_argument("--base", default=None, help="Existing training dataset to exclude/warm-start")
    p_sel.add_argument("--nep", default=None, help="NEP model file (uses SOAP if omitted)")
    p_sel.add_argument("--max-selected", type=int, default=32)
    p_sel.add_argument("--novelty", default="auto")
    p_sel.add_argument("--reduction", choices=("global_mean", "elementwise_mean_std"), default="global_mean")
    p_sel.add_argument("--min-distance", type=float, default=0.6)
    p_sel.add_argument("--filter-unreasonable", action="store_true")
    p_sel.add_argument("-o", "--output", "--out", dest="output", required=True)
    p_sel.add_argument("--report", default=None)
    p_sel.add_argument("--force", action="store_true")
    p_sel.add_argument("--json", action="store_true")

    # ---- label ----
    p_lb = sub.add_parser("label", help="Label structures with VASP, ABACUS, or teacher models")
    p_lb.add_argument("structures")
    p_lb.add_argument(
        "--backend",
        choices=("vasp", "abacus", "mace", "deepmd", "tace", "model"),
        default=None,
    )
    p_lb.add_argument("--input-file", default=None)
    p_lb.add_argument("--resources", default=None)
    p_lb.add_argument("--manifest", "--potcar-manifest", "--resource-manifest", dest="manifest", default=None)
    p_lb.add_argument("--model-path", default=None)
    p_lb.add_argument("--runner", default=None, help="External model-labeling runner command (required for --backend model)")
    p_lb.add_argument("--constrained-elements", nargs="*", default=None)
    p_lb.add_argument("-o", "--output", required=True)
    p_lb.add_argument("--project", default=None)
    p_lb.add_argument("--workdir", default=None)
    p_lb.add_argument("--wait", action="store_true")
    p_lb.add_argument("--poll-interval", type=float, default=5.0)
    p_lb.add_argument("--force", action="store_true")
    p_lb.add_argument("--json", action="store_true")

    # ---- perturb ----
    p_pt = sub.add_parser("perturb", help="Generate deterministically perturbed structures")
    p_pt.add_argument("structures")
    p_pt.add_argument("-n", "--num", type=int, default=50)
    p_pt.add_argument("--cell-pert-fraction", type=float, default=0.03)
    p_pt.add_argument("--max-displacement", type=float, default=0.1)
    p_pt.add_argument("--seed", type=int, default=42)
    p_pt.add_argument("-o", "--output", "--out", dest="output", required=True)
    p_pt.add_argument("--force", action="store_true")
    p_pt.add_argument("--json", action="store_true")

    # ---- task ----
    p_tsk = sub.add_parser("task", help="Inspect, wait on, or cancel async standalone tasks")
    tsk_sub = p_tsk.add_subparsers(dest="task_command", required=True)
    for name in ("status", "wait", "logs", "cancel"):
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
    p_ms.add_argument("-o", "--output", required=True)
    p_ms.add_argument("--json", action="store_true")

    # ---- hidden internal workers ----
    p_wc = sub.add_parser("workflow-controller", help=argparse.SUPPRESS)
    p_wc.add_argument("workflow_dir")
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "smoke":
            res = run_workflow_smoke(args.output)
            _emit(res, as_json=as_json, kind="smoke")
            return 0 if res["ok"] else 1

        if args.command == "doctor":
            rep = run_doctor(
                project_path=args.project,
                check_notifications=args.check_notifications,
            )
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
                proj = init_project(
                    args.profile,
                    args.directory,
                    md_backend=args.md_backend,
                    ensemble=args.ensemble,
                    spin=args.spin,
                    labeling_backend=args.labeling_backend,
                    force=args.force,
                )
                _emit({"ok": True, "project": str(proj)}, as_json=as_json, kind="workflow_init")
                return 0
            if wc == "run":
                res = start_workflow(
                    args.target,
                    output_dir=args.output,
                    prepare_only=args.prepare_only,
                    foreground=args.foreground,
                )
                _emit(res.to_dict(), as_json=as_json, kind="workflow_lifecycle")
                return 0
            if wc == "status":
                rep = inspect_workflow_status(args.workflow_dir, include_jobs=args.jobs)
                _emit(rep.to_dict(), as_json=as_json, kind="workflow_status")
                return 0
            if wc == "resume":
                res = resume_workflow(
                    args.workflow_dir,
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
            res = run_manual_train(
                args.train_file,
                config_file=args.config,
                output_path=args.output,
                backend=args.backend,
                device=args.device,
                torch_backend=args.torch_backend,
                precision=args.precision,
                test_file=args.test_file,
                response_file=args.response_file,
                restart_file=args.restart_file,
                seed=args.seed,
                force=args.force,
                target=_resolve_target(args.project, "training"),
                workdir=args.workdir,
                wait=args.wait,
                poll_interval=args.poll_interval,
            )
            _emit(res.to_dict(), as_json=as_json, kind="manual_task")
            return 0 if res.state in {"completed", "running"} else 1

        if args.command == "md":
            validated_poll_interval(args.poll_interval)
            res = run_manual_md(
                args.structures,
                model_file=args.model,
                output_path=args.output,
                backend=args.backend,
                temperatures=args.temperature,
                pressure_gpa=args.pressure_gpa,
                ensemble=args.ensemble,
                steps=args.steps,
                timestep=args.timestep,
                spin=args.spin,
                template_path=args.template,
                force=args.force,
                target=_resolve_target(args.project, "sampling"),
                workdir=args.workdir,
                wait=args.wait,
                poll_interval=args.poll_interval,
            )
            _emit(res.to_dict(), as_json=as_json, kind="manual_task")
            return 0 if res.state in {"completed", "running"} else 1

        if args.command == "select":
            nov: float | str = "auto" if args.novelty == "auto" else float(args.novelty)
            res = select_from_files(
                args.candidates,
                base_path=args.base,
                output_path=args.output,
                nep_model=args.nep,
                max_selected=args.max_selected,
                novelty=nov,
                reduction=args.reduction,
                filter_unreasonable=args.filter_unreasonable,
                min_distance_factor=args.min_distance,
                report_path=args.report,
                force=args.force,
            )
            _emit(res.report, as_json=as_json, kind="select")
            return 0

        if args.command == "label":
            validated_poll_interval(args.poll_interval)
            proj_cfg = (
                load_project_config(args.project, resolve_paths=True)
                if args.project
                else None
            )
            target = (
                proj_cfg.execution.target_for_stage("labeling")
                if proj_cfg is not None
                else None
            )
            lb = proj_cfg.labeling if proj_cfg is not None else None
            effective_backend = (
                args.backend
                if args.backend is not None
                else (lb.backend if lb is not None else "vasp")
            )
            inherit_lb = lb is not None and (
                args.backend is None or args.backend == lb.backend
            )
            input_file = args.input_file or (lb.input_path if inherit_lb else None)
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
            kpoint_mode = lb.kpoint_mode if inherit_lb else "auto"
            kpoints = lb.kpoints if inherit_lb else None
            kspacing = lb.kspacing if inherit_lb else None
            gamma_centered = lb.gamma_centered if inherit_lb else True
            constrained_elements = (
                tuple(args.constrained_elements)
                if args.constrained_elements is not None
                else (tuple(lb.constrained_elements) if inherit_lb else ())
            )
            hubbard = lb.hubbard if inherit_lb else None
            model_path = args.model_path or (lb.model_path if inherit_lb else None)
            model_name = lb.model_name if inherit_lb else None
            runner = args.runner or (lb.runner if inherit_lb else None)
            device = lb.device if inherit_lb else "auto"
            precision = lb.precision if inherit_lb else "float32"

            res = run_manual_label(
                args.structures,
                output_path=args.output,
                backend=effective_backend,
                input_file=input_file,
                resource_dir=resource_dir,
                manifest_file=manifest_file,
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
            if out.exists() and not args.force:
                raise NepTrainError(f"output already exists: {out} (pass --force to overwrite)")
            frames = perturb(
                args.structures,
                cell_perturbation=args.cell_pert_fraction,
                max_displacement=args.max_displacement,
                count=args.num,
                seed=args.seed,
                exclude_output=out,
            )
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
            if tc == "cancel":
                res = cancel_manual_operation(args.workdir)
                _emit(res.to_dict(), as_json=as_json, kind="manual_task")
                return 0

        if args.command == "data" and args.data_command == "migrate-spin":
            summary = migrate_spin_dataset(args.source, args.output)
            _emit(summary, as_json=as_json)
            return 0

        if args.command == "workflow-controller":
            ws = WorkflowWorkspace.locate(args.workflow_dir)
            run_controller_foreground(ws, args.start_event)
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
    except NepTrainError as error:
        if as_json:
            print(format_error(str(error), as_json=True))
        else:
            print(format_error(str(error), as_json=False, stream=sys.stderr), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
