"""Material-specific starter inputs and checks shared by init and prepare."""

import os
import shlex
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from NepTrain import NepTrainError
from NepTrain.config.schema import ProjectConfig
from NepTrain.scientific.data import optional_dataset_issue, validate_labeled_frames
from NepTrain.scientific.spin import validate_spin_dataset, validate_spin_structure
from NepTrain.scientific.structures import StructureReadError, iter_structure_file, read_structures
from .state import WorkflowError
from NepTrain.backends.labeling.resource_selection import project_resources
from NepTrain.runtime.persistence import atomic_write_text


def starter_nep(elements, backend):
    training = "epoch 500\nbatch 8\nlr 0.005" if backend == "torchnep" else "generation 10000"
    return (
        f"version 4\ntype {len(elements)} {' '.join(elements)}\n"
        "cutoff 5.0 4.0\nn_max 4 4\nbasis_size 4 4\nl_max 4 2 1\nneuron 30\n"
        + training
        + "\nlambda_e 1.0\nlambda_f 1.0\nlambda_v 0.1\n"
    )


def generate_manual_nep(path, backend, train_file, test_file, response_file, restart_file):
    if response_file or restart_file:
        raise NepTrainError("For response or restart training, supply the matching nep.in with --config PATH.")
    elements = set()
    sources = [Path(train_file).expanduser()]
    if test_file and not optional_dataset_issue(Path(test_file).expanduser(), role="Training test dataset"):
        sources.append(Path(test_file).expanduser())
    for source in sources:
        for frame in iter_structure_file(source):
            if validate_spin_structure(frame, require_mforce=False):
                raise NepTrainError("For spin training, supply a spin nep.in or pass --config PATH.")
            elements.update(frame.get_chemical_symbols())
    if not elements:
        raise NepTrainError("Supply a labeled training XYZ with at least one structure.")
    # Publish only complete input and preserve a user file created during the scan.
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        tmp.write(starter_nep(sorted(elements), backend))
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            return
    print(f"Generated {path} for {backend} ({', '.join(sorted(elements))}).", file=sys.stderr)


def declared_elements(text):
    for line in text.splitlines():
        fields = line.partition("#")[0].split()
        if fields and fields[0].lower() == "type":
            if len(fields) < 3 or fields[1] != str(len(fields[2:])):
                raise NepTrainError("invalid type line in nep.in: expected type <count> <elements>")
            return fields[2:]
    return []


def create_starter_nep(cfg):
    path = Path(cfg.training.config_path)
    if path.exists() or cfg.md.spin or cfg.training.backend not in {"torchnep", "gpumd"}:
        return
    sources = [p for route in cfg.sampling.routes for p in route.structures]
    sources.extend([cfg.training.initial_path, cfg.training.supplement_path])
    elements = set()
    for source in dict.fromkeys(sources):
        if source and Path(source).exists():
            for frame in read_structures(source, allow_empty=True):
                elements.update(frame.get_chemical_symbols())
    if elements:
        atomic_write_text(path, starter_nep(sorted(elements), cfg.training.backend))


def pending_inputs(cfg, project_file):
    """Describe the next actions without submitting jobs or probing a cluster."""
    needed = []
    train = Path(cfg.training.initial_path)
    nep = Path(cfg.training.config_path)
    seed = project_file.parent / "seed-train.xyz"
    if not nep.is_file():
        if cfg.md.spin:
            needed.append(f"Supply a spin training input for your elements: {nep}")
        else:
            needed.append(f"NepTrain will generate {nep.name} from your material's elements during preparation.")
    if cfg.labeling.model_path and not Path(cfg.labeling.model_path).is_file():
        needed.append(f"Supply teacher model: {cfg.labeling.model_path}")
    for route in cfg.sampling.routes:
        for raw in route.structures:
            path = Path(raw)
            if not path.exists() or (path.is_dir() and not any(p.is_file() for p in path.rglob("*"))):
                needed.append(f"Add MD starting structures for {route.id}: {path}")
    label_target = cfg.execution.target_for_stage("labeling")
    root = label_target.labeling_resource_path or cfg.labeling.resource_path
    if cfg.labeling.backend in {"vasp", "abacus"} and (not root or "REPLACE" in root):
        needed.append("Set labeling.resource_path to your resource directory in project.yaml")
    for target in cfg.execution.targets.values():
        if target.partition and "REPLACE" in target.partition:
            needed.append(
                f"Set execution.targets.{target.name}.partition and configure {target.setup_script}"
            )
    if not train.is_file():
        if seed.is_file():
            try:
                count = sum(1 for _ in iter_structure_file(seed))
                label_hint = f"Label {count} seed structure{'s' if count != 1 else ''}"
            except StructureReadError as error:
                needed.append(f"Check seed structures: {error}")
                label_hint = "After correcting the seed file, label it"
            command = shlex.join(["neptrain", "label", str(seed), "--project", str(project_file),
                                  "--wait", "-o", str(train)])
            needed.append(f"{label_hint} after setting up the project: {command}")
        else:
            needed.append(f"Provide labeled {train}, or label your seed structures with neptrain label.")
    needed.append(f"Sampling generation budget: {cfg.workflow.max_model_generations} (workflow.max_model_generations)")
    return needed


def prepare_material(cfg: ProjectConfig, project_yaml: str | Path, resource_cache: str | Path) -> ProjectConfig:
    """Validate material inputs before creating a workspace or submitting jobs."""
    problems = []
    required = [r.template_path for r in cfg.sampling.routes]
    for path in [*required, cfg.labeling.input_path, cfg.labeling.model_path, cfg.training.response_path]:
        if path and not Path(path).is_file():
            problems.append(f"required workflow input missing: {path}")
    for name, target in cfg.execution.targets.items():
        if any("REPLACE" in str(value) for value in (target.partition, target.host, target.work_root)):
            problems.append(f"configure the cluster settings under execution.targets.{name}")
        if (
            target.setup_script
            and target.setup_script != "auto"
            and not target.is_remote
            and not Path(target.setup_script).is_file()
        ):
            problems.append(f"execution.targets.{name}.setup_script missing: {target.setup_script}")
    elements = set()
    for path in (cfg.training.initial_path, cfg.training.supplement_path):
        if path:
            try:
                frames = read_structures(path)
                elements.update(symbol for frame in frames for symbol in frame.get_chemical_symbols())
                validate_labeled_frames(frames, require_virial=cfg.schema_version == 8)
                total, spin = validate_spin_dataset(frames, require_mforce=True)
                if bool(spin) != cfg.md.spin or spin not in (0, total):
                    problems.append(f"spin labels do not match project md.spin: {path}")
            except (RuntimeError, ValueError, OSError) as error:
                problems.append(str(error))
    route_elements = set()
    for route in cfg.sampling.routes:
        for path in route.structures:
            try:
                route_elements.update(s for f in read_structures(path, require_spin=cfg.md.spin) for s in f.get_chemical_symbols())
            except (ValueError, OSError) as error:
                problems.append(f"route {route.id}: {error}")
    elements.update(route_elements)
    nep = Path(cfg.training.config_path)
    can_generate = (
        not cfg.md.spin
        and cfg.training.backend in {"gpumd", "torchnep"}
        and nep == Path(project_yaml).resolve().parent / "nep.in"
    )
    if not nep.exists() and can_generate and elements and not problems:
        atomic_write_text(nep, starter_nep(sorted(elements), cfg.training.backend))
    if not nep.is_file():
        if not can_generate:
            problems.append(f"required workflow input missing: {nep}")
    elif cfg.training.backend in {"gpumd", "torchnep"}:
        try:
            missing = sorted(elements.difference(declared_elements(nep.read_text())))
            if missing:
                problems.append(f"{nep}: type line missing {', '.join(missing)}")
        except NepTrainError as error:
            problems.append(str(error))
    if cfg.labeling.hubbard and route_elements.difference(cfg.labeling.hubbard):
        problems.append(
            "labeling.hubbard missing: "
            + ", ".join(sorted(route_elements.difference(cfg.labeling.hubbard)))
        )
    removed = set(cfg.labeling.constrained_elements) - route_elements
    if removed:
        problems.append("review labeling.constrained_elements for absent " + ", ".join(sorted(removed)))
    if cfg.labeling.backend in {"vasp", "abacus"} and not route_elements:
        target = cfg.execution.target_for_stage("labeling")
        root = target.labeling_resource_path or cfg.labeling.resource_path
        if not root or "REPLACE" in root:
            problems.append("set labeling.resource_path to your DFT resource directory")
    if route_elements:
        try:
            cfg = project_resources(cfg, project_yaml, sorted(route_elements), cache=resource_cache)
        except (OSError, RuntimeError, ValueError) as error:
            problems.append(str(error))
    if problems:
        raise WorkflowError("\n".join(problems))
    return cfg


def template_notes(cfg: ProjectConfig):
    """Identify fixed setpoints in a single-ensemble template that differ from its route."""
    notes = []
    for route in cfg.sampling.routes:
        commands = [
            line.partition("#")[0].split() for line in Path(route.template_path).read_text().splitlines()
        ]
        if cfg.md.backend == "gpumd":
            ensembles = [
                c
                for c in commands
                if len(c) >= 5 and c[0] == "ensemble" and c[1].startswith(("nvt_", "npt_"))
            ]
            if len(ensembles) != 1:
                continue
            command = ensembles[0]
            temperatures = command[2:4]
            pressures = command[5:6] if command[1] == "npt_scr" and len(command) == 8 else []
            if command[1] == "npt_tspin" and command[2] == "temp":
                temperatures = command[3:5]
                if "iso" in command:
                    i = command.index("iso")
                    pressures = command[i + 1 : i + 3]
            pressure_scale = 1
        elif cfg.md.backend == "lammps":
            fixes = [c for c in commands if c[:1] == ["fix"] and "temp" in c]
            if len(fixes) != 1 or ["units", "metal"] not in commands:
                continue
            command = fixes[0]
            i = command.index("temp")
            temperatures = command[i + 1 : i + 3]
            pressures = []
            if "iso" in command:
                i = command.index("iso")
                pressures = command[i + 1 : i + 3]
            pressure_scale = 10000
        else:
            continue
        for field, values, expected in (
            ("temperature", temperatures, route.conditions.temperature_path),
            ("pressure", pressures, [pressure_scale * route.conditions.pressure_gpa]),
        ):
            try:
                fixed = {float(value) for value in values}
            except ValueError:
                continue
            if fixed and (len(fixed) != 1 or fixed != set(expected)):
                notes.append(
                    f"{route.id}: {Path(route.template_path).name} sets {field} to {' '.join(values)}; "
                    f"route requests {', '.join(f'{v:g}' for v in expected)} in template units"
                )
    return notes
