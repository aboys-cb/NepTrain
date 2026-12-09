"""Prepare, submit and inspect standalone train, MD and labeling operations."""

import argparse
from pathlib import Path

from NepTrain.core.config import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    DEFAULT_STRUCTURES_PER_MODEL_JOB,
)
from .output import print_manual_status


def _project_path(base, value):
    if value is None:
        return None
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def _manual_sampling_route(project, base, route_id):
    from NepTrain.core.manual import ManualTaskError

    if not project:
        if route_id:
            raise ManualTaskError("--route requires --project")
        return None
    routes = list(project.get("sampling", {}).get("routes") or [])
    if route_id:
        matches = [route for route in routes if route.get("id") == route_id]
        if not matches:
            available = ", ".join(str(route.get("id")) for route in routes)
            raise ManualTaskError(
                f"unknown sampling route {route_id!r}; available routes: {available}"
            )
        selected = dict(matches[0])
    elif len(routes) == 1:
        selected = dict(routes[0])
    else:
        raise ManualTaskError(
            "project defines multiple sampling routes; select one with --route"
        )
    selected["template_path"] = _project_path(base, selected["template_path"])
    return selected


def run_manual_train_command(args):
    from NepTrain.core.manual import (
        prepare_training,
        submit_operation,
        load_manual_project,
        target_from_config,
    )

    project, base = load_manual_project(args.project)
    settings = project.get("training", {})
    target = target_from_config(project, base, args.target, route="training")
    operation = prepare_training(
        args.input,
        backend=args.backend or settings.get("backend", "torchnep"),
        config_file=args.config
        or _project_path(base, settings.get("config_path"))
        or "./nep.in",
        output=args.output,
        workdir=args.workdir,
        target=target,
        test_file=args.test or _project_path(base, settings.get("test_path")),
        restart_file=args.restart,
        device=args.device or settings.get("device", "cuda"),
        torch_backend=args.torch_backend
        or settings.get("torch_backend", "auto"),
        precision=args.precision or settings.get("precision", "float32"),
        use_compile=(
            args.use_compile
            if args.use_compile is not None
            else bool(settings.get("use_compile", False))
        ),
        seed=args.seed if args.seed is not None else int(settings.get("seed", 20260723)),
        force=args.force,
    )
    print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_manual_md_command(args):
    from NepTrain.core.manual import (
        prepare_md,
        submit_operation,
        load_manual_project,
        target_from_config,
    )

    project, base = load_manual_project(args.project)
    settings = project.get("md", {})
    sampling = project.get("sampling", {})
    candidate_pool = sampling.get("candidate_pool", {})
    route = _manual_sampling_route(project, base, args.route)
    route_id = None if route is None else str(route["id"])
    target = target_from_config(
        project,
        base,
        args.target,
        route="sampling",
        sampling_route_id=route_id,
    )
    conditions = dict((route or {}).get("conditions") or {})
    from NepTrain.core.sampling_route import normalized_progression

    progression = normalized_progression((route or {}).get("progression"))
    operation = prepare_md(
        args.input,
        backend=args.backend or settings.get("backend", "lammps"),
        model_file=args.model,
        temperatures=(
            args.temperature
            if args.temperature is not None
            else conditions.get("temperature_path", [300.0])
        ),
        output=args.output,
        workdir=args.workdir,
        target=target,
        steps=(
            args.steps
            if args.steps is not None
            else progression["steps"][args.maturity]
        ),
        seed=(
            getattr(args, "seed", None)
            if getattr(args, "seed", None) is not None
            else int(project.get("workflow", {}).get("seed", 12345))
        ),
        pressure=(
            args.pressure
            if args.pressure is not None
            else float(conditions.get("pressure", 0.0))
        ),
        ensemble=args.ensemble or "nvt",
        template_path=args.template or (route or {}).get("template_path"),
        spin=args.spin
        if args.spin is not None
        else bool(settings.get("spin", False)),
        spin_temperature=args.spin_temperature
        if args.spin_temperature is not None
        else None,
        inference_backend=args.inference_backend
        or settings.get("inference_backend", "auto"),
        lmp=args.lmp or "lmp",
        mpiexec=args.mpiexec or "mpirun",
        mpi_ranks=args.mpi_ranks
        if args.mpi_ranks is not None
        else 1,
        pre_failure_frames=(
            args.pre_failure_frames
            if args.pre_failure_frames is not None
            else int(candidate_pool.get("pre_failure_frames", 2))
        ),
        bad_tail_frames=(
            args.bad_tail_frames
            if args.bad_tail_frames is not None
            else int(candidate_pool.get("bad_tail_frames", 1))
        ),
        health=dict(candidate_pool.get("health") or {}),
        max_concurrent=(
            args.max_concurrent
            if args.max_concurrent is not None
            else DEFAULT_MAX_CONCURRENT
        ),
        force=args.force,
    )
    print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_manual_label_command(args):
    from NepTrain.core.manual import (
        prepare_labeling,
        submit_operation,
        load_manual_project,
        target_from_config,
    )

    project, base = load_manual_project(args.project)
    settings = project.get("labeling", {})
    target = target_from_config(project, base, args.target, route="labeling")
    if args.resources is not None:
        resource_dir = args.resources
    elif target.labeling_resource_path:
        resource_dir = None
    else:
        resource_dir = _project_path(base, settings.get("resource_path"))
    if args.kspacing is not None:
        kpoint_mode = "kspacing"
        kspacing = args.kspacing
    elif args.ka is not None:
        kpoint_mode = "kpoints"
        kspacing = None
    else:
        kpoint_mode = settings.get("kpoint_mode", "auto")
        kspacing = (
            settings.get("kspacing")
            if kpoint_mode == "kspacing"
            else None
        )
    raw_ka = args.ka if args.ka is not None else settings.get("kpoints", [1, 1, 1])
    if isinstance(raw_ka, int):
        ka = [raw_ka, raw_ka, raw_ka]
    else:
        ka = list(raw_ka)
        if len(ka) == 1:
            ka *= 3
    backend = args.backend or settings.get("backend", "vasp")
    operation = prepare_labeling(
        args.input,
        backend=backend,
        output=args.output,
        workdir=args.workdir,
        target=target,
        input_file=args.dft_input
        or _project_path(base, settings.get("input_path")),
        resource_dir=resource_dir,
        resource_manifest=(
            (
                args.potcar_manifest
                or _project_path(base, settings.get("potcar_manifest_path"))
            )
            if backend == "vasp"
            else (
                args.resource_manifest
                or _project_path(base, settings.get("resource_manifest_path"))
            )
        ),
        n_cpu=args.cpus,
        use_gamma=(
            args.gamma
            if args.gamma is not None
            else bool(settings.get("gamma_centered", False))
        ),
        kpoint_mode=kpoint_mode,
        constrained_elements=settings.get("constrained_elements"),
        hubbard=settings.get("hubbard"),
        kspacing=kspacing,
        ka=ka,
        structures_per_job=(
            args.structures_per_job
            if args.structures_per_job is not None
            else int(
                settings.get(
                    "structures_per_job",
                    DEFAULT_STRUCTURES_PER_MODEL_JOB
                    if backend == "model"
                    else DEFAULT_STRUCTURES_PER_LABEL_JOB,
                )
            )
        ),
        max_concurrent=(
            args.max_concurrent
            if args.max_concurrent is not None
            else int(
                settings.get("max_concurrent", DEFAULT_MAX_CONCURRENT)
            )
        ),
        teacher_profile=args.teacher_profile or "ordinary",
        model_file=args.model
        or _project_path(base, settings.get("model_path")),
        model_name=args.model_name or settings.get("model_name"),
        runner=args.runner or settings.get("runner"),
        device=args.device or settings.get("device", "cuda"),
        precision=args.precision
        or settings.get("precision", "float32"),
        force=args.force,
    )
    print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_task_command(args):
    from NepTrain.core.manual import (
        cancel_operation,
        load_operation,
        operation_logs,
        refresh_operation,
        retry_failed,
        wait_operation,
    )

    operation = load_operation(args.run)
    if args.task_action == "status":
        value = refresh_operation(operation)
    elif args.task_action == "wait":
        value = wait_operation(operation, poll_interval=args.poll_interval)
    elif args.task_action == "retry":
        value = retry_failed(operation)
    elif args.task_action == "cancel":
        value = cancel_operation(operation)
    elif args.task_action == "logs":
        value = {
            "protocol": "neptrain.manual-logs.v1",
            "operation_id": operation.operation_id,
            "kind": operation.kind,
            "run_directory": str(operation.root),
            "logs": operation_logs(operation),
        }
    else:  # pragma: no cover - argparse owns this invariant
        raise ValueError(args.task_action)
    print_manual_status(value, json_output=args.json)


def run_manual_worker_command(args):
    from NepTrain.core.manual import run_manual_worker

    return run_manual_worker(args.run, args.index)


def _add_execution_options(parser):
    parser.add_argument(
        "--project",
        help="Schema-v8 project providing reusable execution targets.",
    )
    parser.add_argument("--target", help="Execution target name from project.yaml.")
    parser.add_argument("--workdir", help="Durable run directory.")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for submitted Slurm work and publish the final result.",
    )
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the machine-readable task record.",
    )


def _parse_ka(value):
    values = [item.strip() for item in str(value).split(",")]
    if len(values) == 1:
        values *= 3
    if len(values) != 3 or any(not item.isdigit() for item in values):
        raise argparse.ArgumentTypeError("--ka must be one integer or x,y,z")
    return [int(item) for item in values]


def build_manual_train(subparsers):
    parser = subparsers.add_parser(
        "train", help="Train one NEP model locally or on a configured target."
    )
    parser.set_defaults(func=run_manual_train_command)
    parser.add_argument("input", help="Labeled training extxyz.")
    parser.add_argument("--backend", choices=["gpumd", "torchnep"])
    parser.add_argument("--config")
    parser.add_argument("--test")
    parser.add_argument("--restart")
    parser.add_argument("--device")
    parser.add_argument("--torch-backend", choices=["auto", "loop", "bmm"])
    parser.add_argument("--precision", choices=["float32", "float64"])
    parser.add_argument(
        "--compile",
        dest="use_compile",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", "-o", default="./nep.txt")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_manual_md(subparsers):
    parser = subparsers.add_parser(
        "md", help="Run GPUMD or LAMMPS over structures and temperatures."
    )
    parser.set_defaults(func=run_manual_md_command)
    parser.add_argument("input", help="Structure file, extxyz, or directory.")
    parser.add_argument("--backend", choices=["gpumd", "lammps"])
    parser.add_argument("--model", default="./nep.txt")
    parser.add_argument("--temperature", type=float, nargs="+")
    parser.add_argument("--pressure", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ensemble", choices=["nve", "nvt", "npt"])
    parser.add_argument("--template", help="MD input template, required for GPUMD spin MD.")
    parser.add_argument(
        "--route",
        help=(
            "Sampling route whose template, conditions, progression, and "
            "route-specific target provide defaults."
        ),
    )
    parser.add_argument(
        "--maturity",
        choices=[
            "smoke_passed",
            "short_stable",
            "long_stable",
            "production_ready",
        ],
        default="smoke_passed",
        help="Route progression level used when --steps is omitted.",
    )
    parser.add_argument(
        "--spin", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--spin-temperature", type=float)
    parser.add_argument("--inference-backend", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lmp")
    parser.add_argument("--mpiexec")
    parser.add_argument("--mpi-ranks", type=int)
    parser.add_argument("--pre-failure-frames", type=int)
    parser.add_argument("--bad-tail-frames", type=int)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--output", "-o", default="./trajectory.xyz")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_manual_label(subparsers):
    parser = subparsers.add_parser(
        "label",
        aliases=["dft"],
        help=(
            "Label structures with VASP, ABACUS, a teacher model, or the "
            "development Adapter."
        ),
    )
    parser.set_defaults(func=run_manual_label_command)
    parser.add_argument("input", help="Structure file, extxyz, or directory.")
    parser.add_argument(
        "--backend",
        choices=["vasp", "abacus", "model", "toy"],
    )
    parser.add_argument("--teacher-profile", choices=["ordinary", "spin"])
    parser.add_argument("--input-file", dest="dft_input")
    parser.add_argument("--resources")
    parser.add_argument(
        "--potcar-manifest",
        help=(
            "Local JSON manifest pinning each VASP POTCAR path, SHA256, "
            "TITEL, family, and release."
        ),
    )
    parser.add_argument(
        "--resource-manifest",
        help=(
            "Local JSON manifest pinning ABACUS pseudopotential and orbital "
            "paths and SHA256 values."
        ),
    )
    parser.add_argument("--cpus", type=int)
    parser.add_argument(
        "--gamma", action=argparse.BooleanOptionalAction, default=None
    )
    kpoints = parser.add_mutually_exclusive_group()
    kpoints.add_argument("--kspacing", type=float)
    kpoints.add_argument("--ka", type=_parse_ka)
    parser.add_argument("--structures-per-job", type=int)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--model", help="Fine-tuned teacher model file.")
    parser.add_argument(
        "--model-name",
        help="Stable teacher family/name recorded in label provenance.",
    )
    parser.add_argument(
        "--runner",
        help=(
            "Installed runner command implementing the NepTrain model-label "
            "protocol."
        ),
    )
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--precision", choices=["float32", "float64"])
    parser.add_argument("--output", "-o", default="./labeled.xyz")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_task_commands(subparsers):
    parser = subparsers.add_parser(
        "task", help="Inspect and control a detached manual step."
    )
    actions = parser.add_subparsers(dest="task_action", required=True)
    action_help = {
        "status": "Refresh scheduler state and collect completed results.",
        "logs": "List scheduler log files for the run.",
        "retry": "Resubmit only failed Slurm array elements.",
        "cancel": "Cancel the active Slurm job for the run.",
    }
    for name, help_text in action_help.items():
        command = actions.add_parser(name, help=help_text)
        command.set_defaults(func=run_task_command)
        command.add_argument("run", help="Manual run directory.")
        command.add_argument("--json", action="store_true")
    wait = actions.add_parser(
        "wait", help="Wait until the run completes, fails, or is cancelled."
    )
    wait.set_defaults(func=run_task_command)
    wait.add_argument("run", help="Manual run directory.")
    wait.add_argument("--poll-interval", type=float, default=10.0)
    wait.add_argument("--json", action="store_true")
