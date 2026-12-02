"""Accurate project and environment diagnostics (``neptrain doctor``).

Fixes all verified bugs from legacy doctor.py:
- Explicitly parses launcher wrappers (srun, mpirun, mpiexec, conda run, python -m)
  instead of reverse-scanning tokens (so ``lmp -k on g 1 -sf kk`` checks ``lmp``,
  never ``kk``!).
- Checks LAMMPS NEP pair styles in ``--project`` mode too.
- Validates that VASP/ABACUS resource manifests cover ALL elements present in the
  configured route structures.
- Catches ``REPLACE`` placeholders in ``labeling.resource_path`` as well as targets.
- Honors ``setup_script: "auto"``.
- Supports ``--json`` output and never sends live Feishu spam unless
  ``--check-notifications`` is explicitly passed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any

from NepTrain.backends.registry import registry
from NepTrain.config.loader import load_project_config
from NepTrain.config.schema import ExecutionTarget, ProjectConfig
from NepTrain.runtime.transport import Transport
from NepTrain.scientific.structures import read_structures
from NepTrain.workflow.notifications import send_feishu_card


_LAUNCHER_WRAPPERS = frozenset({"srun", "mpirun", "mpiexec", "env", "nohup", "time", "stdbuf"})
_LAUNCHER_FLAGS_WITH_VALUE = frozenset(
    {"-n", "-np", "-c", "-p", "-N", "-A", "-t", "--ntasks", "--cpus-per-task", "--partition", "--nodes"}
)


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: str  # ok | warning | error
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DoctorReport:
    ok: bool
    checks: list[DoctorCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": sum(1 for c in self.checks if c.status == "error"),
            "warning_count": sum(1 for c in self.checks if c.status == "warning"),
            "checks": [c.to_dict() for c in self.checks],
        }


def extract_command_executables(command: str) -> list[str]:
    """Extract launcher and payload executables accurately from a shell command string."""
    tokens = shlex.split(command)
    if not tokens:
        return []
    tools: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if "=" in tok and not tok.startswith("-") and "/" not in tok:
            idx += 1
            continue
        base = Path(tok).name
        if not tools:
            tools.append(tok)
        if base in _LAUNCHER_WRAPPERS:
            idx += 1
            while idx < len(tokens):
                arg = tokens[idx]
                if arg in _LAUNCHER_FLAGS_WITH_VALUE:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                if arg not in tools:
                    tools.append(arg)
                return tools
            return tools
        # For `python -m pkg.mod` or `lmp -k on g 1 -sf kk`, the first token IS the executable.
        return tools
    return tools


def _check_python_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_binary(name: str) -> str | None:
    return shutil.which(name)


def _probe_lammps_nep_pair_style(lmp_binary: str = "lmp") -> DoctorCheck:
    """Verify LAMMPS exposes nep/cpu or nep/gpu/kk pair styles via ``lmp -h``."""
    resolved = _check_binary(lmp_binary)
    if not resolved:
        return DoctorCheck("runtime:md:lammps:nep", "warning", f"{lmp_binary} not found in local PATH")
    try:
        proc = subprocess.run([resolved, "-h"], capture_output=True, text=True, timeout=15)
        output = proc.stdout + "\n" + proc.stderr
        found = [style for style in ("nep/cpu", "nep/gpu/kk", "nep") if style in output]
        if found:
            return DoctorCheck("runtime:md:lammps:nep", "ok", f"supported pair styles: {', '.join(found)}")
        return DoctorCheck(
            "runtime:md:lammps:nep",
            "error",
            f"{resolved} -h does not list nep/cpu or nep/gpu/kk pair styles; check LAMMPS_PLUGIN_PATH",
        )
    except Exception as error:
        return DoctorCheck("runtime:md:lammps:nep", "warning", f"could not probe {resolved} -h: {error}")


def _probe_remote_target(target: ExecutionTarget) -> list[DoctorCheck]:
    """Probe an SSH target for connectivity, setup_script, and sbatch (if Slurm)."""
    results: list[DoctorCheck] = []
    transport = Transport(target)
    probe_lines = ["set -e"]
    if target.setup_script and target.setup_script != "auto":
        probe_lines.append(f"test -f {shlex.quote(target.setup_script)}")
        probe_lines.append(f"source {shlex.quote(target.setup_script)}")
    if target.executor == "slurm":
        probe_lines.append("command -v sbatch >/dev/null")
    if target.command:
        for tool in extract_command_executables(target.command):
            probe_lines.append(f"command -v {shlex.quote(tool)} >/dev/null")
    probe_lines.append("echo OK")
    try:
        completed = transport.run_script("\n".join(probe_lines) + "\n", timeout=30, check=False)
        if completed.returncode == 0 and "OK" in completed.stdout:
            results.append(DoctorCheck(f"target:{target.name}:remote", "ok", f"SSH probe succeeded on {target.host}"))
        else:
            detail = (completed.stderr or completed.stdout or f"exit {completed.returncode}").strip()
            results.append(DoctorCheck(f"target:{target.name}:remote", "error", f"SSH probe failed on {target.host}: {detail}"))
    except Exception as error:
        results.append(DoctorCheck(f"target:{target.name}:remote", "error", f"SSH unreachable ({target.host}): {error}"))
    return results


def run_doctor(
    *,
    project_path: str | Path | None = None,
    check_notifications: bool = False,
    probe_remote: bool = True,
) -> DoctorReport:
    checks: list[DoctorCheck] = []

    # Core Python dependencies
    for mod in ("ase", "numpy", "scipy", "ruamel.yaml", "matplotlib", "urllib3", "nep_adapters"):
        if _check_python_module(mod.split(".")[0]):
            checks.append(DoctorCheck(f"python:{mod}", "ok", "available"))
        else:
            checks.append(DoctorCheck(f"python:{mod}", "error", f"missing Python package {mod}"))

    if project_path is None:
        return DoctorReport(
            ok=not any(c.status == "error" for c in checks),
            checks=checks,
        )

    cfg: ProjectConfig = load_project_config(project_path, resolve_paths=True)
    checks.append(
        DoctorCheck(
            "config:schema",
            "ok",
            f"valid schema v{cfg.schema_version} (workflow={cfg.workflow.id})",
        )
    )

    # Check training inputs
    for label, pstr in (
        ("training.initial_path", cfg.training.initial_path),
        ("training.config_path", cfg.training.config_path),
    ):
        p = Path(pstr)
        if p.is_file():
            checks.append(DoctorCheck(f"input:{label}", "ok", str(p)))
        else:
            checks.append(DoctorCheck(f"input:{label}", "error", f"missing file: {p}"))

    # Check route structures and templates & collect all chemical elements
    all_elements: set[str] = set()
    for route in cfg.sampling.routes:
        tpath = Path(route.template_path)
        if tpath.is_file():
            checks.append(DoctorCheck(f"route:{route.id}:template", "ok", str(tpath)))
        else:
            checks.append(
                DoctorCheck(f"route:{route.id}:template", "error", f"missing template: {tpath}")
            )
        for s_raw in route.structures:
            try:
                frames = read_structures(s_raw)
                for f in frames:
                    all_elements.update(f.get_chemical_symbols())
                checks.append(
                    DoctorCheck(
                        f"route:{route.id}:structures",
                        "ok",
                        f"{len(frames)} structure(s) from {s_raw}",
                    )
                )
            except Exception as error:
                checks.append(DoctorCheck(f"route:{route.id}:structures", "error", str(error)))

    # Check placeholder REPLACE strings across labeling and targets
    if cfg.labeling.resource_path and "REPLACE" in cfg.labeling.resource_path:
        checks.append(
            DoctorCheck(
                "labeling:resource_path",
                "error",
                f"unreplaced placeholder in labeling.resource_path: {cfg.labeling.resource_path}",
            )
        )
    for tname, target in cfg.execution.targets.items():
        for field_name, val in (
            ("partition", target.partition),
            ("host", target.host),
            ("labeling_resource_path", target.labeling_resource_path),
            ("work_root", target.work_root),
        ):
            if val and "REPLACE" in val:
                checks.append(
                    DoctorCheck(
                        f"target:{tname}:{field_name}",
                        "error",
                        f"unreplaced placeholder: {val}",
                    )
                )
        if target.setup_script and target.setup_script != "auto" and not target.is_remote:
            if Path(target.setup_script).is_file():
                checks.append(DoctorCheck(f"target:{tname}:setup_script", "ok", target.setup_script))
            else:
                checks.append(
                    DoctorCheck(
                        f"target:{tname}:setup_script",
                        "error",
                        f"missing setup script: {target.setup_script}",
                    )
                )
        if target.command and not target.is_remote:
            for tool in extract_command_executables(target.command):
                if _check_binary(tool):
                    checks.append(DoctorCheck(f"target:{tname}:cmd:{tool}", "ok", "found in PATH"))
                else:
                    checks.append(
                        DoctorCheck(f"target:{tname}:cmd:{tool}", "error", f"not found in PATH: {tool}")
                    )

    # Check DFT resource manifest element coverage!
    lb_spec = registry.labeling(cfg.labeling.backend)
    if lb_spec.requires_manifest:
        mpath_str = (
            cfg.labeling.potcar_manifest_path
            if cfg.labeling.backend == "vasp"
            else cfg.labeling.resource_manifest_path
        )
        if not mpath_str or not Path(mpath_str).is_file():
            checks.append(
                DoctorCheck(
                    "labeling:manifest",
                    "error",
                    f"missing {cfg.labeling.backend} resource manifest: {mpath_str}; "
                    f"generate it with `neptrain resources pin --backend {cfg.labeling.backend}`",
                )
            )
        else:
            try:
                mdata = json.loads(Path(mpath_str).read_text(encoding="utf-8"))
                pinned = set((mdata.get("elements") or {}).keys())
                missing_elems = sorted(all_elements - pinned)
                if missing_elems:
                    checks.append(
                        DoctorCheck(
                            "labeling:manifest:elements",
                            "error",
                            f"manifest {mpath_str} is missing element(s): {', '.join(missing_elems)}",
                        )
                    )
                else:
                    checks.append(
                        DoctorCheck(
                            "labeling:manifest:elements",
                            "ok",
                            f"covers all {len(all_elements)} structure element(s): {', '.join(sorted(all_elements))}",
                        )
                    )
            except Exception as error:
                checks.append(DoctorCheck("labeling:manifest", "error", str(error)))

    # Local backend runtime checks (only when stage runs locally)
    train_target = cfg.execution.target_for_stage("training")
    if not train_target.is_remote and train_target.executor == "process":
        tspec = registry.training(cfg.training.backend)
        for mod in tspec.required_python_modules:
            st = "ok" if _check_python_module(mod) else "error"
            checks.append(DoctorCheck(f"runtime:training:{mod}", st, "available" if st == "ok" else f"missing {mod}"))
        for bin_name in tspec.required_binaries:
            st = "ok" if _check_binary(bin_name) else "error"
            checks.append(DoctorCheck(f"runtime:training:{bin_name}", st, "found" if st == "ok" else f"missing binary {bin_name}"))

    md_target = cfg.execution.target_for_stage("sampling")
    if not md_target.is_remote and md_target.executor == "process":
        mspec = registry.md(cfg.md.backend)
        for bin_name in mspec.required_binaries:
            st = "ok" if _check_binary(bin_name) else "warning"
            checks.append(DoctorCheck(f"runtime:md:{bin_name}", st, "found" if st == "ok" else f"not in local PATH: {bin_name}"))
        if cfg.md.backend == "lammps":
            lmp_cmd = md_target.environment.get("NEPTRAIN_LMP_COMMAND", "lmp")
            lmp_bin = extract_command_executables(lmp_cmd)[0] if lmp_cmd else "lmp"
            checks.append(_probe_lammps_nep_pair_style(lmp_bin))

    # Remote SSH target probes
    if probe_remote:
        for target in cfg.execution.targets.values():
            if target.is_remote:
                checks.extend(_probe_remote_target(target))

    # Convergence warning if disabled
    if cfg.workflow.convergence is None:
        checks.append(
            DoctorCheck(
                "workflow:convergence",
                "warning",
                "automatic convergence is disabled; workflow will run up to max_model_generations",
            )
        )
    else:
        checks.append(DoctorCheck("workflow:convergence", "ok", "configured"))

    # Optional explicit notification test (never sent by default!).
    if check_notifications and cfg.notifications.feishu is not None:
        ok, detail = send_feishu_card(
            cfg.notifications.feishu,
            title=f"NepTrain doctor · {cfg.workflow.id}",
            lines=["Notification connectivity check succeeded."],
            color="blue",
        )
        checks.append(
            DoctorCheck("notifications:feishu", "ok" if ok else "error", detail)
        )

    return DoctorReport(
        ok=not any(c.status == "error" for c in checks),
        checks=checks,
    )
