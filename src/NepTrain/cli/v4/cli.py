#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/10/24 14:33
# @Author  : 兵
# @email    : 1747193328@qq.com
import argparse
from pathlib import Path
import sys

from NepTrain import NepTrainError, __version__
from .doctor import build_doctor, run_doctor as run_doctor
from .output import (
    print_json as _print_json,
    print_workflow_control as _print_workflow_control,
    print_workflow_status as _print_workflow_status,
)
from .tasks import (
    build_manual_label,
    build_manual_md,
    build_manual_train,
    build_task_commands,
    run_manual_label_command as run_manual_label_command,
    run_manual_md_command as run_manual_md_command,
    run_manual_train_command as run_manual_train_command,
    run_manual_worker_command,
    run_task_command as run_task_command,
)


def init_template(args):
    from NepTrain.core.template import init_template as implementation
    return implementation(args)


def run_perturb(args):
    from NepTrain.core.perturb import run_perturb as implementation
    return implementation(args)


def run_select(args):
    from NepTrain.core.select import run_select as implementation
    return implementation(args)


def run_smoke_command(args):
    from dataclasses import asdict

    from NepTrain.core.smoke import run_smoke

    report = run_smoke(
        args.output,
        profile=args.profile,
        seed=args.seed,
        max_selected=args.max_selected,
        force=args.force,
    )
    result = {"protocol": "neptrain.smoke.v1", "smoke": asdict(report)}
    if args.iterations:
        from NepTrain.core.toy_iteration import run_toy_iteration_smoke

        iteration = run_toy_iteration_smoke(
            Path(args.output) / "iteration",
            profile="spin" if args.profile == "recovery" else args.profile,
            generations=args.iterations,
            seed=args.seed,
            max_selected=args.max_selected,
            force=args.force,
        )
        result["iteration"] = asdict(iteration)
    if args.workflow:
        from NepTrain.core.workflow_smoke import run_workflow_smoke

        result["workflow"] = run_workflow_smoke(
            Path(args.output) / "workflow",
            profile="spin" if args.profile == "recovery" else args.profile,
            seed=args.seed,
        )
    _print_json(result)


def run_project_command(args):
    """Start from either a project YAML file or a prepared workflow."""

    from NepTrain.core.workflow import (
        WorkflowError,
        initial_sampling_summary,
        prepare_workflow,
        start_workflow,
        workflow_status,
    )

    project = Path(args.project).expanduser()
    if args.prepare_only and (getattr(args, "foreground", False) or getattr(args, "poll_interval", None) is not None):
        raise WorkflowError("--prepare-only cannot be combined with --foreground or --poll-interval")
    if project.is_dir():
        invalid = [
            option
            for option, value in (
                ("--initial-training", args.initial_training),
                ("--output", args.output),
                ("--workflow-id", args.workflow_id),
                ("--prepare-only", args.prepare_only),
            )
            if value
        ]
        if invalid:
            raise WorkflowError(
                f"{', '.join(invalid)} can only be used with a project "
                "YAML file"
            )
    else:
        initial_training = args.initial_training
        output = args.output
        if not initial_training or not output:
            from NepTrain.core.config import ConfigError, load_config

            try:
                config, _ = load_config(project)
            except ConfigError as error:
                raise WorkflowError(
                    f"invalid project configuration: {error}"
                ) from error
            value = config.get("training", {}).get("initial_path")
            if value and not initial_training:
                path = Path(value).expanduser()
                initial_training = str(
                    (project.parent / path).resolve()
                    if not path.is_absolute()
                    else path.resolve()
                )
            if not output:
                workflow_id = str(config.get("workflow", {}).get("id") or args.workflow_id or "").strip()
                if workflow_id:
                    output = str((project.parent / workflow_id).resolve())
        if not initial_training or not output:
            raise WorkflowError(
                "starting from a project file requires "
                "training.initial_path (or --initial-training) and "
                "workflow.id (or --output)"
            )
        preparation = prepare_workflow(
            project,
            initial_training,
            output,
            workflow_id=args.workflow_id,
        )
        project = preparation.output_dir
        if args.prepare_only:
            status = workflow_status(project)
            payload = {
                "protocol": "neptrain.workflow-control.v1",
                "workflow_id": preparation.workflow_id,
                "project": str(project),
                "manifest": str(preparation.manifest),
                "action": "prepare" if status.state == "prepared" else "noop",
                "state": status.state,
                "next_action": status.next_action,
            }
            if status.state == "prepared":
                payload["initial_sampling"] = initial_sampling_summary(preparation)
            _print_workflow_control(payload, json_output=getattr(args, "json", False))
            return 0
    result = start_workflow(
        project, foreground=getattr(args, "foreground", False),
        poll_interval=getattr(args, "poll_interval", None),
    )
    payload = _workflow_resume_payload(result)
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return payload.get("controller_exit_code", 0)


def run_status_command(args):
    from dataclasses import asdict
    from NepTrain.core.workflow import workflow_status

    status = workflow_status(
        args.project, verify=getattr(args, "verify", False), report_config_errors=True
    )
    if args.json:
        _print_json(
            {
                "protocol": "neptrain.workflow-status.v1",
                **asdict(status),
            }
        )
    else:
        _print_workflow_status(
            status, show_jobs=args.jobs, details=getattr(args, "details", False)
        )


def run_resume_command(args):
    from NepTrain.core.workflow import resume_workflow

    result = resume_workflow(
        args.project, release_scenarios=tuple(args.release_scenario),
        foreground=args.foreground, poll_interval=args.poll_interval,
    )
    payload = _workflow_resume_payload(result)
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return result.controller_exit_code or 0


def run_restart_command(args):
    from dataclasses import asdict

    from NepTrain.core.workflow import restart_workflow
    from NepTrain.core.workflow_workspace import WorkflowWorkspace

    result = restart_workflow(
        args.project,
        generation=args.generation,
        from_stage=args.from_stage,
        task_scope=args.tasks,
        dry_run=args.dry_run,
        force=args.force,
        foreground=args.foreground,
        poll_interval=args.poll_interval,
    )
    payload = asdict(result)
    payload["protocol"] = "neptrain.workflow-restart.v1"
    payload["manifest"] = str(result.manifest)
    payload["project"] = str(WorkflowWorkspace.locate(result.manifest).root)
    if result.controller_pid is None:
        payload.pop("controller_pid")
    if result.controller_exit_code is None:
        payload.pop("controller_exit_code")
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return result.controller_exit_code or 0


def _workflow_resume_payload(result):
    from dataclasses import asdict
    from NepTrain.core.workflow_workspace import WorkflowWorkspace

    payload = asdict(result)
    payload["protocol"] = "neptrain.workflow-control.v1"
    payload["manifest"] = str(result.manifest)
    payload["project"] = str(WorkflowWorkspace.locate(result.manifest).root)
    if result.controller_pid is not None:
        payload.pop("controller_exit_code", None)
    elif result.controller_exit_code is not None:
        payload.pop("controller_pid", None)
    else:
        payload.pop("controller_pid", None)
        payload.pop("controller_exit_code", None)
    return payload


def run_extend_command(args):
    from NepTrain.core.workflow import extend_workflow, workflow_status

    preparation = extend_workflow(args.project, args.generations)
    budget_change = next(change for change in preparation.config_changes
                         if change["field"] == "workflow.max_model_generations")
    previous_total, total = budget_change["before"], budget_change["after"]
    _print_workflow_control(
        {
            "protocol": "neptrain.workflow-extend.v1",
            "workflow_id": preparation.workflow_id,
            "total_model_generations": total,
            "previous_model_generations": previous_total,
            "added_generations": total - previous_total,
            "config_changes": preparation.config_changes,
            "project": str(preparation.output_dir),
            "next_action": workflow_status(preparation.output_dir).next_action,
        },
        json_output=getattr(args, "json", False),
    )


def run_stop_command(args):
    from NepTrain.core.controller import stop_workflow

    result = stop_workflow(args.project, cancel_jobs=bool(args.cancel_jobs))
    _print_workflow_control(
        {
            "protocol": "neptrain.workflow-stop.v1",
            **result,
            "action": "stop",
        },
        json_output=getattr(args, "json", False),
    )


def run_controller_command(args):
    from NepTrain.core.controller import run_controller

    return run_controller(args.project, poll_interval=args.poll_interval)


def run_stage_worker_command(args):
    from NepTrain.core.execution import run_stage_worker

    return run_stage_worker(args.bundle)


def run_stage_verify_command(args):
    from NepTrain.core.execution import verify_stage_task

    verify_stage_task(args.bundle)
    return 0


def run_stage_verify_many_command(args):
    from NepTrain.core.execution import verify_stage_tasks

    verify_stage_tasks(args.bundles)
    return 0


def build_perturb(subparsers):
    parser = subparsers.add_parser(
        "perturb",
        help="Generate perturbed structures.",
    )
    parser.set_defaults(func=run_perturb)
    parser.add_argument(
        "model_path",
        help="Structure file or directory containing XYZ/VASP structures.",
    )
    parser.add_argument(
        "--num",
        "-n",
        type=int,
        default=20,
        help="Number of perturbations generated per input structure.",
    )
    parser.add_argument(
        "--cell-perturbation",
        "--cell",
        "-c",
        dest="cell_pert_fraction",
        type=float,
        default=0.03,
        help="Maximum cell deformation fraction, default 0.03.",
    )
    parser.add_argument(
        "--max-displacement",
        "--distance",
        "-d",
        type=float,
        dest="max_displacement",
        default=0.1,
        help="Maximum Cartesian displacement amplitude in Å, default 0.1.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible perturbations, default 42.",
    )
    parser.add_argument(
        "--out",
        "-o",
        dest="out_file_path",
        default="./perturb.xyz",
        help="Output extxyz path, default ./perturb.xyz.",
    )
    parser.add_argument(
        "--append",
        "-a",
        action="store_true",
        help="Append to an existing output file.",
    )

def build_smoke(subparsers):
    parser = subparsers.add_parser(
        "smoke",
        help="Run the deterministic Toy Teacher workflow-development smoke.",
    )
    parser.set_defaults(func=run_smoke_command)
    parser.add_argument(
        "--profile", choices=["ordinary", "spin", "recovery"], default="ordinary"
    )
    parser.add_argument("--output", default="./outputs/smoke")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--max-selected", type=int, default=8)
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Also run a resumable progressive Toy workflow for this many generations.",
    )
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Also run the fixed active-learning decision/recovery suite with deterministic backend doubles (no real MD or DFT).",
    )
    parser.add_argument("--force", action="store_true")


def build_select(subparsers):
    parser_select = subparsers.add_parser(
        "select",
        help="Select structures manually with the production FPS policy.",
    )
    parser_select.set_defaults(func=run_select)

    parser_select.add_argument(
        "trajectory_paths",
        nargs="+",
        help="Candidate extxyz trajectory files.",
    )
    parser_select.add_argument(
        "--base",
        "-base",
        help="Optional reference extxyz dataset used to warm-start FPS.",
    )
    parser_select.add_argument(
        "--nep",
        "-nep",
        help="NEP model used for descriptors; without it SOAP is used.",
    )
    parser_select.add_argument(
        "--backend",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="NEPAdapters descriptor backend, default auto.",
    )
    parser_select.add_argument(
        "--descriptor-reduction",
        choices=("global_mean", "elementwise_mean_std"),
        default="global_mean",
        help=(
            "Structure descriptor reduction: historical global_mean or "
            "element-preserving elementwise_mean_std."
        ),
    )
    parser_select.add_argument(
        "--max-selected",
        "-max",
        type=int,
        default=20,
        help="Maximum number of selected structures, default 20.",
    )
    parser_select.add_argument(
        "--min-novelty",
        "--min-distance",
        "--min_distance",
        "-d",
        type=float,
        dest="min_novelty",
        default=0.01,
        help="Strict normalized descriptor novelty threshold, default 0.01.",
    )
    parser_select.add_argument(
        "--filter",
        "-f",
        type=float,
        const=0.6,
        nargs="?",
        default=False,
        help="Reject short bonds using this covalent-radius coefficient.",
    )
    parser_select.add_argument(
        "--rejected-out",
        help="Optional extxyz output for structures rejected by --filter.",
    )
    parser_select.add_argument(
        "--out",
        "-o",
        dest="out_file_path",
        default="./selected.xyz",
        help="Selected extxyz output, default ./selected.xyz.",
    )
    parser_select.add_argument(
        "--report",
        help="Selection JSON report; defaults beside --out.",
    )

    group = parser_select.add_argument_group("SOAP parameters")
    group.add_argument("--r-cut", "--r_cut", "-r", type=float, default=6.0)
    group.add_argument("--n-max", "--n_max", "-n", type=int, default=8)
    group.add_argument("--l-max", "--l_max", "-l", type=int, default=6)

def run_model_worker_command(args):
    from NepTrain.backends.labeling.interface import LabelingError

    try:
        if args.adapter == "mace":
            from NepTrain.backends.runners.mace import label_frames

            label_frames(
                args.model,
                args.input,
                args.output,
                device=args.device,
                precision=args.precision,
            )
        elif args.adapter == "deepmd":
            from NepTrain.backends.runners.deepmd import label_frames

            label_frames(
                args.model,
                args.input,
                args.output,
                device=args.device,
                precision=args.precision,
                head=args.head,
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
    except (OSError, RuntimeError, ValueError) as error:
        raise LabelingError(str(error)) from error
    return 0


def run_spin_migration_command(args):
    from NepTrain.core.spin import migrate_spin_dataset

    result = migrate_spin_dataset(
        args.input,
        args.output,
        force=args.force,
    )
    if args.json:
        _print_json(result)
    else:
        print(
            f"Migrated {result['spin_frames']}/{result['frames']} spin frames "
            f"to {result['output']}"
        )
        print(f"Removed legacy fields: {result['legacy_fields_removed']}")


def build_data_commands(subparsers):
    parser = subparsers.add_parser(
        "data",
        help="Validate or explicitly migrate scientific dataset contracts.",
    )
    actions = parser.add_subparsers(dest="data_action", required=True)
    migrate = actions.add_parser(
        "migrate-spin",
        help="Rewrite legacy spins/mforces aliases to spin/mforce atomically.",
    )
    migrate.set_defaults(func=run_spin_migration_command)
    migrate.add_argument("input")
    migrate.add_argument("output")
    migrate.add_argument("--force", action="store_true")
    migrate.add_argument("--json", action="store_true")


def build_workflow_commands(subparsers):
    parser = subparsers.add_parser(
        "workflow", help="Prepare and control an automated active-learning workflow."
    )
    actions = parser.add_subparsers(dest="workflow_action", required=True)
    init = actions.add_parser("init", help="Create a strict schema-v8 project.")
    init.set_defaults(func=init_template)
    init.add_argument("--profile", choices=["local", "slurm"], default="slurm")
    init.add_argument("--ensemble", choices=["npt", "nvt"], default="npt")
    init.add_argument("--spin", action="store_true")
    init.add_argument(
        "--dft-backend",
        choices=["vasp", "abacus"],
        default="vasp",
    )
    init.add_argument("--directory", default=".")
    init.add_argument("--force", action="store_true")

    run = actions.add_parser(
        "run",
        help=(
            "Create a workflow from project YAML, or start an existing "
            "prepared workflow directory."
        ),
    )
    run.set_defaults(func=run_project_command)
    run.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    run.add_argument("project", help="Project YAML or prepared workflow directory.")
    run.add_argument("--initial-training")
    run.add_argument("--output")
    run.add_argument("--workflow-id")
    run.add_argument("--prepare-only", action="store_true")

    status = actions.add_parser(
        "status", help="Show scientific progress and current execution state."
    )
    status.set_defaults(func=run_status_command)
    status.add_argument("project")
    status.add_argument("--json", action="store_true")
    status.add_argument("--verify", action="store_true",
                        help="Verify workflow input and artifact integrity when reporting status.")
    status.add_argument(
        "--details",
        action="store_true",
        help="Show all evaluated generations and optional test diagnostics.",
    )
    status.add_argument(
        "--jobs",
        action="store_true",
        help="Show execution tasks grouped by generation, stage, and attempt.",
    )

    resume = actions.add_parser(
        "resume", help="Continue a previously started workflow."
    )
    resume.set_defaults(func=run_resume_command)
    resume.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    resume.add_argument("--release-scenario", action="append", default=[], metavar="ID",
                        help="Release this paused scenario after diagnosis (repeatable).")
    resume.add_argument("project")

    restart = actions.add_parser(
        "restart",
        help="Restart the latest unfinished generation from an explicit stage.",
    )
    restart.set_defaults(func=run_restart_command)
    restart.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    restart.add_argument("project")
    restart.add_argument("--generation", type=int,
                         help="Check that the latest unfinished generation has this number (default: use the latest).")
    restart.add_argument(
        "--from",
        dest="from_stage",
        required=True,
        help="First stage to execute again.",
    )
    restart.add_argument(
        "--tasks",
        choices=["failed", "all"],
        default="failed",
        help=(
            "For a retained task group, retry only failed tasks (default) "
            "or rebuild every task."
        ),
    )
    restart.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the restart plan without changing workflow state.",
    )
    restart.add_argument(
        "--force", action="store_true",
        help="Abandon attempts whose exit is unconfirmed and use new task directories. Does not cancel old jobs; they may still consume resources.",
    )
    for command in (run, resume, restart):
        command.add_argument("--foreground", action="store_true",
                             help="Wait for the controller and return its exit code.")
        command.add_argument("--poll-interval", type=float, metavar="SECONDS",
                             help="Override the controller poll interval (finite, at least 0.2 seconds).")

    extend = actions.add_parser(
        "extend", help="Increase the maximum model-generation budget."
    )
    extend.set_defaults(func=run_extend_command)
    extend.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    extend.add_argument("project")
    extend.add_argument("generations", type=int, metavar="TOTAL_GENERATIONS",
                        help="New total sampling-generation budget, not the number to add (e.g. 10 -> 15 adds 5).")

    stop = actions.add_parser(
        "stop", help="Stop the controller and cancel its current compute jobs."
    )
    stop.set_defaults(func=run_stop_command)
    stop.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    stop.add_argument("project")
    cancellation = stop.add_mutually_exclusive_group()
    cancellation.set_defaults(cancel_jobs=True)
    cancellation.add_argument(
        "--keep-jobs",
        dest="cancel_jobs",
        action="store_false",
        help="Stop only the controller and keep current compute jobs running.",
    )


def build_internal_commands(subparsers):
    controller = subparsers.add_parser("controller", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    controller.set_defaults(func=run_controller_command)
    controller.add_argument("project")
    controller.add_argument("--poll-interval", type=float)

    worker = subparsers.add_parser("stage-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    worker.set_defaults(func=run_stage_worker_command)
    worker.add_argument("bundle")

    verifier = subparsers.add_parser("stage-verify", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    verifier.set_defaults(func=run_stage_verify_command)
    verifier.add_argument("bundle")

    verifier_many = subparsers.add_parser(
        "stage-verify-many",
        help=argparse.SUPPRESS,
    )
    subparsers._choices_actions.pop()
    verifier_many.set_defaults(func=run_stage_verify_many_command)
    verifier_many.add_argument("bundles", nargs="+")

    manual = subparsers.add_parser("manual-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    manual.set_defaults(func=run_manual_worker_command)
    manual.add_argument("run")
    manual.add_argument("index", type=int)

    model = subparsers.add_parser("model-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    model.set_defaults(func=run_model_worker_command)
    model.add_argument("adapter", choices=["mace", "deepmd", "tace"])
    model.add_argument("--head")
    model.add_argument("--fidelity-index", type=int)
    model.add_argument("--model", required=True)
    model.add_argument("--input", required=True)
    model.add_argument("--output", required=True)
    model.add_argument("--device", choices=["cpu", "cuda"], required=True)
    model.add_argument(
        "--precision",
        choices=["float32", "float64"],
        required=True,
    )


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        argv = sys.argv[1:]
        options = argv[:argv.index("--")] if "--" in argv else argv
        if options[:1] == ["workflow"] and "--json" in options:
            command = options[1] if len(options) >= 2 and not options[1].startswith("-") else "workflow"
            _workflow_json_error(command, message)
            self.exit(2)
        super().error(message)


def _workflow_json_error(command, message):
    _print_json({"protocol": "neptrain.workflow-error.v1", "command": command, "error": message})
    return 2


def main(argv=None):
    parser = _ArgumentParser(
        prog="neptrain",
        description=(
            "Run individual NEP training, MD, labeling and sampling steps, "
            "or compose the same steps into an automated workflow."
        ),
    )
    parser.add_argument("-v", "--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar=(
            "{train,md,label,select,perturb,workflow,task,data,doctor,smoke}"
        ),
    )
    build_manual_train(subparsers)
    build_manual_md(subparsers)
    build_manual_label(subparsers)
    build_select(subparsers)
    build_perturb(subparsers)
    build_workflow_commands(subparsers)
    build_task_commands(subparsers)
    build_data_commands(subparsers)
    build_doctor(subparsers)
    build_smoke(subparsers)
    build_internal_commands(subparsers)
    try:
        import argcomplete

        argcomplete.autocomplete(parser)
    except ImportError:
        pass
    args = parser.parse_args(argv)
    try:
        if args.command == "workflow" and getattr(args, "poll_interval", None) is not None:
            from NepTrain.core.config import validated_poll_interval
            args.poll_interval = validated_poll_interval(args.poll_interval)
        result = args.func(args)
        return result if type(result) is int else None
    except SystemExit as error:
        if args.command == "workflow" and getattr(args, "json", False) and isinstance(error.code, str):
            return _workflow_json_error(args.workflow_action, error.code.removeprefix("NepTrain: error: "))
        raise
    except (NepTrainError, OSError) as error:
        if args.command == "workflow" and getattr(args, "json", False):
            return _workflow_json_error(args.workflow_action, str(error))
        parser.exit(2, f"NepTrain: error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
