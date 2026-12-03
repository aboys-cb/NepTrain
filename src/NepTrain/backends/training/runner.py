"""Training seam with GPUMD and TorchNEP adapters."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import inspect
from itertools import count
import json
import os
import logging
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Mapping

from ase.data import atomic_numbers
import numpy as np

from NepTrain import NepTrainError
from NepTrain.scientific.reporting import build_training_report, build_training_parity_reports
from NepTrain.scientific.data import optional_dataset_issue
from NepTrain.scientific.spin import validate_spin_dataset
from NepTrain.scientific.structures import StructureReadError, read_structures


class TrainingError(RuntimeError, NepTrainError):
    """Raised when training fails or does not produce its promised artifacts."""


@dataclass(frozen=True)
class TrainingRequest:
    config_file: Path
    train_file: Path
    output_dir: Path
    test_file: Path | None = None
    restart_file: Path | None = None
    finetune_file: Path | None = None
    continue_steps: int = 10_000
    device: str = "cuda"
    torch_backend: str = "auto"
    precision: str = "float32"
    use_compile: bool = False
    seed: int = 20260723
    response_file: Path | None = None


@dataclass(frozen=True)
class TrainingResult:
    backend: str
    best_model: Path
    final_model: Path | None
    checkpoint: Path | None
    outputs: Mapping[str, Path] = field(default_factory=dict)


from NepTrain.scientific.data import (
    ScientificDataError,
    validate_consistent_labeled_frames,
    validate_labeled_frames,
)


def _validate_training_data(path: Path) -> tuple[bool, tuple[str, ...]]:
    try:
        frames = read_structures(path)
    except StructureReadError as error:
        raise TrainingError(str(error)) from error
    _, spin_frames = validate_spin_dataset(frames, require_mforce=True)
    try:
        validate_consistent_labeled_frames(frames)
    except ScientificDataError as error:
        raise TrainingError(str(error)) from error
    symbols = {
        symbol
        for frame in frames
        for symbol in frame.get_chemical_symbols()
    }
    if not symbols:
        raise TrainingError("training data contains no atoms")
    elements = tuple(sorted(symbols, key=atomic_numbers.__getitem__))
    return spin_frames > 0, elements


def _replace_gpumd_keyword(
    lines: list[str],
    keyword: str,
    value: str,
) -> None:
    pattern = re.compile(
        rf"^([ \t]*{re.escape(keyword)}[ \t]+)"
        r"([^#\r\n]*?)"
        r"([ \t]*(?:#.*)?)"
        r"(\r?\n)?$"
    )
    matches = [
        (index, pattern.match(line))
        for index, line in enumerate(lines)
        if pattern.match(line) is not None
    ]
    if len(matches) > 1:
        raise TrainingError(
            f"GPUMD training config defines {keyword!r} more than once"
        )
    if not matches:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += "\n"
        lines.append(f"{keyword} {value}\n")
        return
    index, match = matches[0]
    assert match is not None
    newline = match.group(4) or ""
    lines[index] = f"{match.group(1)}{value}{match.group(3)}{newline}"


def _prepare_gpumd_inputs(
    request: TrainingRequest,
    elements: tuple[str, ...],
) -> None:
    request.output_dir.mkdir(parents=True, exist_ok=True)
    lines = request.config_file.read_text(encoding="utf-8").splitlines(
        keepends=True
    )
    if not any(
        re.match(r"^[ \t]*type[ \t]+", line)
        for line in lines
    ):
        _replace_gpumd_keyword(
            lines,
            "type",
            f"{len(elements)} {' '.join(elements)}",
        )
    if not any(
        re.match(r"^[ \t]*generation[ \t]+", line)
        for line in lines
    ):
        _replace_gpumd_keyword(lines, "generation", "100000")
    if request.restart_file is not None:
        _replace_gpumd_keyword(
            lines, "generation", str(request.continue_steps)
        )
        _replace_gpumd_keyword(lines, "lambda_1", "0")
    (request.output_dir / "nep.in").write_text(
        "".join(lines), encoding="utf-8"
    )

    sources = [(request.train_file, request.output_dir / "train.xyz")]
    if request.test_file is not None:
        sources.append((request.test_file, request.output_dir / "test.xyz"))
    else:
        # A reused run directory must not reintroduce an old optional test set.
        (request.output_dir / "test.xyz").unlink(missing_ok=True)
    for source, target in sources:
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    if request.restart_file is not None:
        source, target = request.restart_file, request.output_dir / "nep.restart"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)


def _process_failure_reason(
    returncode: int,
    stderr: Path,
    stdout: Path,
) -> str:
    lines: list[str] = []
    for path in (stderr, stdout):
        if path.is_file():
            lines.extend(
                line.strip()
                for line in path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if line.strip()
            )
    detail = lines[-1] if lines else "no output detail"
    return f"exit code {returncode}: {detail}"


def _validate_adapter_model(path: Path, *, expects_spin: bool) -> None:
    try:
        import nep_adapters
    except ImportError as error:  # pragma: no cover - required dependency path
        raise TrainingError(
            "NEPAdapters is required to validate the trained model"
        ) from error
    try:
        info = nep_adapters.inspect_model(path)
    except Exception as error:
        raise TrainingError(
            "training produced a model that NEPAdapters cannot load; "
            "check that the trainer's model format and spin descriptor match "
            "the installed NEPAdapters runtime"
        ) from error
    if info.supports("spin") != expects_spin:
        raise TrainingError(
            "trained model spin capability does not match the training dataset"
        )


def latest_gpumd_attempt(root: Path) -> tuple[int, Path]:
    """Find the most recently reserved GPUMD run by its attempt number."""
    latest = (1, root)
    for entry in root.glob("gpumd-attempt-*"):
        number = entry.name.removeprefix("gpumd-attempt-")
        if number.isdecimal() and entry.is_dir() and int(number) > latest[0]:
            latest = (int(number), entry)
    return latest


def _gpumd_run_directory(root: Path) -> Path:
    """Keep the first run flat and isolate later attempts from previous files."""
    root.mkdir(parents=True, exist_ok=True)
    if not any(root.iterdir()):
        try:
            # Claim an empty directory even if another trainer starts concurrently.
            (root / "nep.out").touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            return root
    latest, _ = latest_gpumd_attempt(root)
    for number in count(latest + 1):
        attempt = root / f"gpumd-attempt-{number:04d}"
        try:
            attempt.mkdir()
        except FileExistsError:
            continue
        return attempt


def _train_gpumd(
    request: TrainingRequest,
    elements: tuple[str, ...],
    *,
    spin: bool,
) -> TrainingResult:
    if request.finetune_file is not None:
        raise TrainingError("GPUMD training does not support finetune_file")
    if request.restart_file is not None and not request.restart_file.is_file():
        raise TrainingError(
            f"GPUMD restart does not exist: {request.restart_file}"
        )
    if request.continue_steps <= 0:
        raise TrainingError("continue_steps must be positive")
    request = replace(request, output_dir=_gpumd_run_directory(request.output_dir))
    _prepare_gpumd_inputs(request, elements)
    checkpoint = request.output_dir / "nep.restart"
    initial_checkpoint = checkpoint.stat() if request.restart_file is not None else None
    model = request.output_dir / "nep.txt"
    stdout = request.output_dir / "nep.out"
    stderr = request.output_dir / "nep.err"
    command = shlex.split(os.environ.get("NEPTRAIN_NEP_COMMAND", "nep"))
    if not command:
        raise TrainingError("NEPTRAIN_NEP_COMMAND must not be empty")
    try:
        with stdout.open("w", encoding="utf-8") as stdout_handle, stderr.open(
            "w", encoding="utf-8", buffering=1
        ) as stderr_handle:
            completed = subprocess.run(
                command,
                stdout=stdout_handle,
                stderr=stderr_handle,
                cwd=request.output_dir,
                check=False,
            )
    except OSError as error:
        raise TrainingError(
            f"could not start GPUMD NEP trainer {command[0]!r}: {error}"
        ) from error
    if completed.returncode != 0:
        raise TrainingError(
            "GPUMD NEP training failed with "
            + _process_failure_reason(
                completed.returncode, stderr, stdout
            )
        )
    if not model.is_file():
        raise TrainingError("GPUMD training completed without nep.txt")
    generated_checkpoint = None
    if checkpoint.is_file():
        stat = checkpoint.stat()
        if initial_checkpoint is None or (
            stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size
        ) != (
            initial_checkpoint.st_ino, initial_checkpoint.st_ctime_ns,
            initial_checkpoint.st_mtime_ns, initial_checkpoint.st_size,
        ):
            generated_checkpoint = checkpoint
    outputs = {
        path.name: path
        for path in sorted(request.output_dir.glob("*.out"))
        if path.is_file()
    }
    output_log = request.output_dir / "output.log"
    if output_log.is_file():
        outputs[output_log.name] = output_log
    return TrainingResult(
        backend="gpumd",
        best_model=model,
        final_model=model,
        checkpoint=generated_checkpoint,
        outputs=outputs,
    )


def _launch_torchnep_distributed(
    options: dict, gpu_count: int, output_dir: Path,
) -> None:
    """Run only the trainer on each rank; the stage worker owns publication."""
    with tempfile.TemporaryDirectory(prefix=".torchnep-ddp-", dir=output_dir) as directory:
        request_file = Path(directory).resolve() / "request.json"
        request_file.write_text(json.dumps(options), encoding="utf-8")
        command = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", f"--nproc-per-node={gpu_count}",
            "--max-restarts=0", "--module", "NepTrain.backends.training.torchnep_worker",
            str(request_file),
        ]
        # Inherit the stage's process group, CUDA visibility, environment and
        # log streams. Slurm/task cancellation must terminate the ranks too.
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            raise TrainingError(
                f"TorchNEP distributed training failed (exit code {completed.returncode}). "
                "See the task log for the failing rank; no model was published."
            )


def _train_torchnep(request: TrainingRequest) -> TrainingResult:
    if request.restart_file is not None and request.finetune_file is not None:
        raise TrainingError("TorchNEP restart_file and finetune_file are mutually exclusive")
    if request.test_file is not None and request.test_file.is_file():
        raise TrainingError(
            "TorchNEP currently owns its split through nep.in; remove training.test_path"
        )
    try:
        from torchnep import train_nep
    except ImportError as error:  # pragma: no cover - installation failure path
        raise TrainingError(
            "TorchNEP backend requested but torchnep is not installed"
        ) from error
    import torch

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise TrainingError(
            "Run NepTrain once per task, without torchrun. NepTrain launches "
            "distributed TorchNEP training internally."
        )
    gpu_count = torch.cuda.device_count() if request.device == "cuda" else 1
    if request.device == "cuda" and int(os.environ.get("SLURM_JOB_NUM_NODES", "1")) > 1:
        raise TrainingError("TorchNEP workflow training currently supports one node; request --nodes=1.")

    trainer = train_nep
    if gpu_count > 1:
        try:
            from torchnep import train_nep_sharded
        except ImportError as error:
            raise TrainingError(
                "Multiple GPUs are visible, but TorchNEP has no train_nep_sharded "
                "entry point. Upgrade TorchNEP or request one GPU."
            ) from error
        trainer = train_nep_sharded

    random.seed(request.seed)
    np.random.seed(request.seed % (2**32))
    torch.manual_seed(request.seed)
    torch.cuda.manual_seed_all(request.seed)

    request.output_dir.mkdir(parents=True, exist_ok=True)
    options = dict(
        config_file=str(request.config_file.resolve()),
        data_file=str(request.train_file.resolve()),
        output_dir=str(request.output_dir.resolve()),
        device=request.device,
        precision=request.precision,
        use_compile=request.use_compile,
        restart=bool(request.restart_file or request.finetune_file),
        finetune_from=str(request.finetune_file.resolve()) if request.finetune_file else None,
        resume_from=str(request.restart_file.resolve()) if request.restart_file else None,
    )
    parameters = inspect.signature(trainer).parameters
    if request.response_file is not None:
        if "response_file" not in parameters and not any(
            item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
        ):
            raise TrainingError("training.response_path requires TorchNEP with response_file support")
        if not request.response_file.is_file():
            raise TrainingError(f"TorchNEP response file does not exist: {request.response_file}")
        options["response_file"] = str(request.response_file.resolve())
    if "backend" in parameters or any(
        item.kind is inspect.Parameter.VAR_KEYWORD
        for item in parameters.values()
    ):
        options["backend"] = request.torch_backend
    elif request.torch_backend != "auto":
        logging.getLogger(__name__).warning(
            "This TorchNEP version selects its execution backend automatically; "
            "training.torch_backend=%s is ignored.", request.torch_backend
        )
    if "run_seed" in parameters:
        options["run_seed"] = request.seed
    if gpu_count > 1:
        options.pop("device")  # The distributed trainer binds LOCAL_RANK to CUDA.
        # Some releases have different defaults between their two APIs. Keep
        # initialization and reporting consistent with single-device training.
        single_parameters = inspect.signature(train_nep).parameters
        for name in ("use_gpumd_qscaler", "print_interval", "prediction_interval"):
            parameter = single_parameters.get(name)
            if name in parameters and parameter is not None and parameter.default is not inspect.Parameter.empty:
                options[name] = parameter.default
        print(f"TorchNEP training: {gpu_count} GPUs, distributed data parallel (one process per GPU).", flush=True)
        _launch_torchnep_distributed(options, gpu_count, request.output_dir)
    else:
        print(f"TorchNEP training: single device ({request.device}).", flush=True)
        train_nep(**options)
    best = request.output_dir / "nep_best.txt"
    if not best.is_file():
        raise TrainingError("TorchNEP training completed without nep_best.txt")
    canonical = request.output_dir / "nep.txt"
    shutil.copyfile(best, canonical)
    final = request.output_dir / "nep_final.txt"
    checkpoint = request.output_dir / "checkpoint.pt"
    outputs = {
        path.name: path
        for path in sorted(request.output_dir.glob("*.out"))
        if path.is_file()
    }
    for name in ("output.log", "checkpoint_stage1.pt"):
        path = request.output_dir / name
        if path.is_file():
            outputs[name] = path
    return TrainingResult(
        backend="torchnep",
        best_model=canonical,
        final_model=final if final.is_file() else None,
        checkpoint=checkpoint if checkpoint.is_file() else None,
        outputs=outputs,
    )


def train(request: TrainingRequest, backend: str) -> TrainingResult:
    """Train a model and return the artifacts produced by this attempt.

    GPUMD uses an empty output directory directly. A nonempty directory
    keeps its files and receives a fresh attempt subdirectory. The paths in
    the returned result identify the model, checkpoint and reports.
    """

    if not request.train_file.is_file():
        raise TrainingError(f"training data does not exist: {request.train_file}")
    if not request.config_file.is_file():
        raise TrainingError(f"training config does not exist: {request.config_file}")
    expects_spin, elements = _validate_training_data(request.train_file)
    if request.test_file is not None:
        issue = optional_dataset_issue(request.test_file, role="Training test dataset")
        if issue:
            logging.getLogger(__name__).warning(issue)
            request = replace(request, test_file=None)
    if backend == "gpumd":
        result = _train_gpumd(request, elements, spin=expects_spin)
    elif backend == "torchnep":
        result = _train_torchnep(request)
    else:
        raise TrainingError("training backend must be gpumd or torchnep")
    _validate_adapter_model(result.best_model, expects_spin=expects_spin)
    report_dir = result.best_model.parent
    report = build_training_report(
        report_dir,
        backend=result.backend,
        loss_path=result.outputs.get("loss.out"),
    )
    outputs = dict(result.outputs)
    outputs[report.report.name] = report.report
    if report.chart is not None:
        outputs[report.chart.name] = report.chart
    outputs.update(
        build_training_parity_reports(
            report_dir,
            outputs=result.outputs,
            backend=backend,
            model=result.final_model if backend == "torchnep" else result.best_model,
        )
    )
    return replace(result, outputs=outputs)
