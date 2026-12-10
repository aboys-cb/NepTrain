"""Check the executables, Python packages and resources used by project targets."""

from pathlib import Path
import shlex


def _doctor_resource_contract(config, project):
    """Resolve the authoritative resource contract for a labeling Adapter."""

    backend = str(config.get("labeling", {}).get("backend", "vasp"))
    if backend not in {"vasp", "abacus"}:
        return None
    labeling = config["labeling"]
    execution = config["execution"]
    target_name = str(execution["stage_targets"]["labeling"])
    target = execution["targets"][target_name]
    resource_root = (
        target.get("labeling_resource_path")
        or labeling.get("resource_path")
    )
    if not resource_root:
        raise ValueError("labeling Adapter has no configured resource root")
    if not target.get("labeling_resource_path"):
        candidate = Path(str(resource_root)).expanduser()
        if not candidate.is_absolute():
            resource_root = str((project.parent / candidate).resolve())
    if backend == "vasp":
        from NepTrain.backends.labeling.vasp.resources import vasp_resource_files

        manifest = Path(
            str(labeling["potcar_manifest_path"])
        ).expanduser()
        label = "VASP POTCAR"
        records = vasp_resource_files(
            manifest if manifest.is_absolute() else project.parent / manifest
        )
    elif backend == "abacus":
        from NepTrain.backends.labeling.abacus.resources import abacus_resource_files

        manifest = Path(
            str(labeling["resource_manifest_path"])
        ).expanduser()
        label = "ABACUS pseudopotential/orbital"
        records = abacus_resource_files(
            manifest if manifest.is_absolute() else project.parent / manifest
        )
    else:  # validated schema owns this invariant
        raise ValueError(f"unsupported labeling backend: {backend}")
    return target_name, str(resource_root), label, records


def _doctor_resource_probe(resource_root, records):
    lines = [
        "set -eo pipefail",
        f"resource_root={shlex.quote(str(resource_root))}",
        'case "$resource_root" in "~/"*) '
        'resource_root="$HOME/${resource_root#~/}";; esac',
        'test -d "$resource_root" || { '
        'echo "resource root is missing: $resource_root" >&2; exit 3; }',
        "if command -v sha256sum >/dev/null; then",
        "  file_sha256() { sha256sum \"$1\" | awk '{print $1}'; }",
        "elif command -v shasum >/dev/null; then",
        "  file_sha256() { shasum -a 256 \"$1\" | awk '{print $1}'; }",
        "else",
        '  echo "sha256sum or shasum is required" >&2',
        "  exit 4",
        "fi",
    ]
    for record in records:
        relative = str(record["path"])
        expected = str(record["sha256"])
        lines.extend(
            [
                f"resource_path=\"$resource_root\"/{shlex.quote(relative)}",
                'test -f "$resource_path" || { '
                'echo "resource file is missing: $resource_path" >&2; exit 5; }',
                'actual=$(file_sha256 "$resource_path")',
                f'test "$actual" = {shlex.quote(expected)} || {{ '
                'echo "resource hash mismatch: $resource_path" >&2; exit 6; }',
            ]
        )
    return "\n".join(lines) + "\n"


def _doctor_command_tools(command: str) -> list[str]:
    """Return the launcher and payload executables from a configured command."""

    import shlex

    tokens = shlex.split(command)
    if not tokens:
        return []
    tools = [tokens[0]]
    for token in reversed(tokens[1:]):
        if (
            token.startswith("-")
            or token.replace(".", "", 1).isdigit()
            or ("=" in token and "/" not in token)
        ):
            continue
        if token not in tools:
            tools.append(token)
        break
    return tools


def _doctor_target_requirements(config, target_name, target, *, base_dir=None):
    """Resolve the commands and Python packages used on one project target."""

    execution = config["execution"]
    stage_targets = execution["stage_targets"]
    roles = {
        role
        for role, name in stage_targets.items()
        if str(name) == target_name
    }
    if target_name in {
        str(name)
        for name in execution.get("sampling_route_targets", {}).values()
    }:
        roles.add("sampling")

    tools = []
    packages = []

    def add_command(command):
        tools.extend(_doctor_command_tools(command))

    if target.executor == "slurm":
        tools.extend(["sbatch", "squeue", "sacct"])
    add_command(target.command)
    environment = target.environment
    if "training" in roles:
        backend = str(config["training"]["backend"])
        if backend == "gpumd":
            add_command(environment.get("NEPTRAIN_NEP_COMMAND", "nep"))
        elif backend == "torchnep":
            packages.append("torchnep")
    if "sampling" in roles:
        backend = str(config["md"]["backend"])
        if backend == "gpumd":
            add_command(environment.get("NEPTRAIN_GPUMD_COMMAND", "gpumd"))
        elif backend == "lammps":
            add_command(environment.get("NEPTRAIN_LMP_COMMAND", "lmp"))
            if (target.cpus_per_task or 1) > 1:
                add_command(environment.get("NEPTRAIN_MPIEXEC", "mpirun"))
    if "labeling" in roles:
        labeling = config["labeling"]
        backend = str(labeling.get("backend", "vasp"))
        if backend == "vasp":
            from NepTrain.backends.labeling.vasp.io import default_vasp_command

            command = environment.get("NEPTRAIN_VASP_COMMAND")
            if command is None:
                input_file = labeling.get("input_path")
                if input_file is not None:
                    input_file = Path(input_file).expanduser()
                    if not input_file.is_absolute() and base_dir is not None:
                        input_file = Path(base_dir) / input_file
                command = default_vasp_command(input_file)
            add_command(command)
        elif backend == "abacus":
            add_command(
                environment.get(
                    "NEPTRAIN_ABACUS_COMMAND",
                    "mpirun -n 1 abacus",
                )
            )
        elif backend == "model":
            runner = shlex.split(str(labeling["runner"]))
            if runner:
                tools.append(runner[0])
            if len(runner) >= 3 and runner[:2] == [
                "neptrain",
                "model-worker",
            ]:
                if runner[2] == "mace":
                    packages.append("mace.calculators")
                elif runner[2] == "deepmd":
                    packages.append("deepmd.calculator")
                elif runner[2] == "tace":
                    tools.append("tace-eval")
    return (
        sorted(set(tools)),
        sorted(set(packages)),
        sorted(roles),
    )


def _doctor_target_probe(target, tools, packages, setup_path):
    import shlex

    lines = ["set -eo pipefail"]
    if setup_path is not None:
        if setup_path.is_file():
            lines.append(setup_path.read_text(encoding="utf-8"))
        else:
            setup_text = str(setup_path)
            setup_source = (
                f'"$HOME"/{shlex.quote(setup_text[2:])}'
                if setup_text.startswith("~/")
                else shlex.quote(setup_text)
            )
            lines.extend(
                [
                    f"test -r {setup_source} || {{ "
                    f"echo {shlex.quote(f'missing setup script: {setup_path}')} "
                    ">&2; exit 2; }",
                    f"source {setup_source}",
                ]
            )
    for key, value in target.environment.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.extend(["set +e", "status=0"])
    required_tools = [*tools]
    if packages and "python" not in required_tools:
        required_tools.append("python")
    for tool in required_tools:
        lines.append(
            f"command -v {shlex.quote(tool)} >/dev/null || {{ "
            f"echo {shlex.quote(f'missing command: {tool}')} >&2; status=1; }}"
        )
    for package in packages:
        lines.append(
            "python -c "
            + shlex.quote(
                "import importlib, sys; importlib.import_module(sys.argv[1])"
            )
            + " "
            + shlex.quote(package)
            + " >/dev/null 2>&1 || { "
            + f"echo {shlex.quote(f'missing Python package: {package}')} >&2; "
            + "status=1; }"
        )
    lines.append('exit "$status"')
    return "\n".join(lines) + "\n"


def _doctor_run_probe(target, script, *, timeout_message):
    import subprocess

    command = (
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            target.host,
            "bash",
            "-s",
        ]
        if target.host
        else ["bash", "-s"]
    )
    try:
        return subprocess.run(
            command,
            input=script,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            command,
            124,
            stdout="",
            stderr=timeout_message,
        )


def run_doctor(args, *, project_config=None):
    import importlib.util
    import os
    import shlex
    import shutil
    import subprocess
    import tempfile

    failures = []
    package_status = {}
    config = None
    project = None
    if args.project:
        from NepTrain.core.config import ConfigError, load_config

        project = Path(args.project).expanduser().resolve()
        try:
            config = project_config if project_config is not None else load_config(project)[0]
        except ConfigError as error:
            raise SystemExit(
                f"NepTrain: error: invalid project configuration: {error}"
            ) from error

    training_backend = (
        args.training_backend
        or (str(config["training"]["backend"]) if config else "gpumd")
    )
    md_backend = (
        args.md_backend
        or (str(config["md"]["backend"]) if config else "gpumd")
    )
    selected_inference = (
        args.inference_backend
        or (
            str(config["md"].get("inference_backend", "auto"))
            if config
            else "cpu"
        )
    )
    print(
        "CHECK "
        f"training={training_backend} md={md_backend} "
        f"inference={selected_inference}"
    )

    for package in ("nep_adapters", "ase"):
        available = importlib.util.find_spec(package) is not None
        package_status[package] = available
        print(f"{'OK' if available else 'FAIL'} package {package}")
        if not available:
            failures.append(package)

    model_info = None
    if config is not None:
        from NepTrain.core.project_checks import check_project_inputs

        print("Project checks (FAIL requires a fix; WARN is advisory):")
        for level, detail in (check_project_inputs(config, project.parent) if project_config is None else ()):
            print(f"{level} {detail}")
            if level == "FAIL":
                failures.append(detail)
        from NepTrain.core.execution_protocol import ExecutionTarget

        checked_config = {
            **config,
            "training": {
                **config["training"],
                "backend": training_backend,
            },
            "md": {
                **config["md"],
                "backend": md_backend,
                "inference_backend": selected_inference,
            },
        }
        try:
            # The project checker already reported missing/ambiguous selections.
            resolved = config.get("labeling", {})
            resource_contract = (_doctor_resource_contract(config, project)
                                 if project_config is None or resolved.get("potcar_manifest_path")
                                 or resolved.get("resource_manifest_path") else None)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            resource_contract = None
            failures.append("labeling resource contract")
            print(f"FAIL Labeling resource manifest: {error}")
            print(
                "  Check labeling.resource_path and any explicit resource choices in project.yaml."
            )
        labeling = config.get("labeling", {})
        labeling_backend = str(labeling.get("backend", "vasp"))
        if labeling_backend == "model":
            teacher = Path(str(labeling["model_path"])).expanduser()
            if not teacher.is_absolute():
                teacher = (project.parent / teacher).resolve()
            available = teacher.is_file()
            print(f"{'OK' if available else 'FAIL'} teacher model {teacher}")
            if not available:
                failures.append(f"teacher model {teacher}")
        resolved_targets = {}
        for name, raw_target in config["execution"]["targets"].items():
            value = {k: v for k, v in raw_target.items() if v is not None}
            if value.get("setup_script") == "auto":
                value.pop("setup_script")
            raw_setup = value.get("setup_script")
            setup_path = None
            if raw_setup:
                setup_text = str(raw_setup)
                candidate = Path(setup_text).expanduser()
                local_candidate = (
                    (project.parent / candidate).resolve()
                    if not candidate.is_absolute()
                    else candidate
                )
                if local_candidate.is_file():
                    value["setup_script"] = str(local_candidate)
                    setup_path = local_candidate
                else:
                    setup_path = Path(setup_text)
            target = ExecutionTarget.from_mapping(str(name), value)
            resolved_targets[str(name)] = target
            try:
                tools, packages, roles = _doctor_target_requirements(
                    checked_config,
                    str(name),
                    target,
                    base_dir=project.parent,
                )
                probe = _doctor_target_probe(
                    target,
                    tools,
                    packages,
                    setup_path,
                )
                completed = _doctor_run_probe(
                    target,
                    probe,
                    timeout_message="probe timed out after 30s",
                )
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                failures.append(f"execution target {name}")
                print(f"FAIL execution target {name}: {error}")
                print(
                    "  Check this target's setup_script, command, host, and labeling inputs, then rerun doctor."
                )
                continue
            available = completed.returncode == 0
            location = target.host or "local"
            role_text = ",".join(roles) if roles else "unused"
            print(
                f"{'OK' if available else 'FAIL'} execution target {name} "
                f"({target.executor} on {location}; roles={role_text})"
            )
            if not available:
                failures.append(f"execution target {name}")
                detail = (completed.stderr or completed.stdout).strip()
                if detail:
                    print(f"  {detail}")
        if resource_contract is not None:
            target_name, resource_root, label, records = resource_contract
            target = resolved_targets[target_name]
            completed = _doctor_run_probe(
                target,
                _doctor_resource_probe(resource_root, records),
                timeout_message="resource probe timed out after 30s",
            )
            available = completed.returncode == 0
            location = target.host or "local"
            print(
                f"{'OK' if available else 'FAIL'} {label} resources "
                f"on {target_name} ({location})"
            )
            if not available:
                failures.append(f"{label} resources on {target_name}")
                detail = (completed.stderr or completed.stdout).strip()
                if detail:
                    print(f"  {detail}")
    else:
        if training_backend == "torchnep":
            available = importlib.util.find_spec("torchnep") is not None
            print(f"{'OK' if available else 'FAIL'} package torchnep")
            if not available:
                failures.append("torchnep")
        else:
            for tool in _doctor_command_tools(
                os.environ.get("NEPTRAIN_NEP_COMMAND", "nep")
            ):
                available = shutil.which(tool) is not None
                print(f"{'OK' if available else 'FAIL'} GPUMD trainer {tool}")
                if not available:
                    failures.append(tool)
        if md_backend == "gpumd":
            for tool in _doctor_command_tools(
                os.environ.get("NEPTRAIN_GPUMD_COMMAND", "gpumd")
            ):
                available = shutil.which(tool) is not None
                print(f"{'OK' if available else 'FAIL'} GPUMD MD {tool}")
                if not available:
                    failures.append(tool)

    if args.model and package_status["nep_adapters"]:
        from nep_adapters import inspect_model
        from NepTrain.core.nep.calculator import resolve_backend

        model_info = inspect_model(args.model)
        selected_inference = resolve_backend(args.model, selected_inference)
        print(
            f"OK model type={model_info.model_type} elements={','.join(model_info.elements)} "
            f"backend={selected_inference}"
        )
    if config is None and md_backend == "lammps":
        lmp_tokens = shlex.split(args.lmp)
        executable = shutil.which(lmp_tokens[0]) if lmp_tokens else None
        print(f"{'OK' if executable else 'FAIL'} LAMMPS executable {args.lmp}")
        if not executable:
            failures.append("lammps")
        else:
            probe_command = [*lmp_tokens, "-h"]
            try:
                completed = subprocess.run(
                    probe_command,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except subprocess.TimeoutExpired:
                completed = subprocess.CompletedProcess(
                    probe_command,
                    124,
                    stdout="",
                    stderr="LAMMPS help probe timed out after 30s",
                )
            help_text = completed.stdout + completed.stderr
            pair = "nep/gpu/kk" if selected_inference == "cuda" else "nep/cpu"
            pair_available = pair in help_text
            print(f"{'OK' if pair_available else 'FAIL'} LAMMPS pair style {pair}")
            if not pair_available:
                failures.append(pair)
    if (
        config is None
        and args.structure
        and args.model
        and md_backend == "lammps"
        and not failures
    ):
        from NepTrain.core.xyz import read_atoms
        from NepTrain.core.md import MdRequest, run_md

        atoms = read_atoms(args.structure, index=0)
        spin = bool(model_info and model_info.supports("spin"))
        with tempfile.TemporaryDirectory(prefix="neptrain-doctor-") as directory:
            root = Path(directory)
            run_md(
                MdRequest(
                    atoms=atoms,
                    model_file=Path(args.model),
                    output_dir=root / "run",
                    output_file=root / "trajectory.xyz",
                    temperature=300,
                    spin_temperature=300 if spin else None,
                    steps=1,
                    timestep=0.0001,
                    spin=spin,
                    inference_backend=selected_inference,
                    lmp_command=args.lmp,
                    mpiexec=args.mpiexec,
                    mpi_ranks=args.mpi_ranks,
                ),
                "lammps",
            )
        print(f"OK real LAMMPS smoke at mpi_ranks={args.mpi_ranks}")
    if config is not None:
        feishu = config.get("notifications", {}).get("feishu", {})
        if feishu and project_config is None:
            from NepTrain.core.notifications import doctor_probe

            workflow_id = str(
                config.get("workflow", {}).get("id") or project.stem
            )
            result = doctor_probe(
                feishu,
                workflow_id=workflow_id,
                project_path=project,
            )
            print(
                f"{'OK' if result.ok else 'FAIL'} Feishu webhook "
                "signature and delivery"
            )
            if not result.ok:
                failures.append("Feishu webhook")
                print(f"  {result.detail}")
    if failures:
        print(
            f"Project check failed: {len(failures)} issues require a fix. Follow the guidance above, then rerun doctor."
        )
        raise SystemExit("Doctor failed: " + ", ".join(failures))
    print("Doctor completed successfully.")


def build_doctor(subparsers):
    parser = subparsers.add_parser("doctor", help="Check selected runtime capabilities.")
    parser.set_defaults(func=run_doctor)
    parser.add_argument(
        "--training-backend",
        choices=["gpumd", "torchnep"],
        help="Override project training.backend; default gpumd without --project.",
    )
    parser.add_argument(
        "--md-backend",
        choices=["gpumd", "lammps"],
        help="Override project md.backend; default gpumd without --project.",
    )
    parser.add_argument(
        "--inference-backend",
        choices=["auto", "cpu", "cuda"],
        help=(
            "Override project md.inference_backend; default cpu without "
            "--project."
        ),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--structure", default=None)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--mpi-ranks", type=int, default=1)
    parser.add_argument(
        "--project",
        default=None,
        help="Check every execution target in a project YAML.",
    )
