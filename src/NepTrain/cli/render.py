"""Human-readable terminal formatting for NepTrain CLI commands.

Zero external dependencies: uses clean aligned key-value blocks, compact ASCII
tables, and subtle ANSI colors automatically enabled only on interactive TTYs
(respecting ``NO_COLOR``). ``--json`` mode bypasses this module completely so
machine-readable contracts remain stable.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from typing import Any, Mapping, Sequence, TextIO

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_RED = "\x1b[31m"
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_CYAN = "\x1b[36m"


def _use_color(stream: TextIO, color: bool | None = None) -> bool:
    if color is not None:
        return color
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _style(text: str, *codes: str, enabled: bool) -> str:
    if not enabled or not codes:
        return text
    return "".join(codes) + text + _RESET


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _pad(text: str, width: int, align: str = "left") -> str:
    extra = max(0, width - _visible_len(text))
    if align == "right":
        return (" " * extra) + text
    return text + (" " * extra)


def _badge(label: str, *, color_code: str, enabled: bool) -> str:
    return _style(f"[{label}]", _BOLD, color_code, enabled=enabled)


def _state_badge(state: str, *, enabled: bool) -> str:
    s = str(state or "unknown").lower()
    if s in {"completed", "ok", "pass", "passed"}:
        return _badge(s.upper(), color_code=_GREEN, enabled=enabled)
    if s in {"running", "active", "submitting"}:
        return _badge(s.upper(), color_code=_CYAN, enabled=enabled)
    if s in {"paused", "warning", "warn", "cancelling"}:
        return _badge(s.upper(), color_code=_YELLOW, enabled=enabled)
    if s in {"failed", "error", "failed_runtime", "failed_scientific"}:
        return _badge(s.upper(), color_code=_RED, enabled=enabled)
    return _badge(s.upper(), color_code=_DIM, enabled=enabled)


def _fmt_float(value: Any, *, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if abs_num < 1e-3 or abs_num >= 1e4:
        return f"{num:.2e}"
    return f"{num:.{digits}f}".rstrip("0").rstrip(".")


def _section(title: str, *, color: bool) -> str:
    return _style(title, _BOLD, enabled=color)


def _kv_lines(
    rows: Sequence[tuple[str, Any]],
    *,
    color: bool,
    indent: str = "  ",
) -> list[str]:
    filtered = [
        (label, val)
        for label, val in rows
        if val is not None and val != "" and val != [] and val != {}
    ]
    if not filtered:
        return []
    key_width = max(len(label) for label, _ in filtered)
    out: list[str] = []
    for label, val in filtered:
        key_txt = _style(label.ljust(key_width), _DIM, enabled=color)
        out.append(f"{indent}{key_txt} : {val}")
    return out


def _table_lines(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    aligns: Sequence[str] | None = None,
    color: bool,
    indent: str = "  ",
) -> list[str]:
    if not rows:
        return []
    n_cols = len(headers)
    eff_aligns = list(aligns) if aligns else ["left"] * n_cols
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _visible_len(cell))

    header_cells = [
        _style(_pad(h, widths[i], eff_aligns[i]), _BOLD, enabled=color)
        for i, h in enumerate(headers)
    ]
    sep_cells = [_style("-" * widths[i], _DIM, enabled=color) for i in range(n_cols)]
    lines = [
        indent + "  ".join(header_cells),
        indent + "  ".join(sep_cells),
    ]
    for row in rows:
        cells = [_pad(cell, widths[i], eff_aligns[i]) for i, cell in enumerate(row)]
        lines.append(indent + "  ".join(cells))
    return lines


def _format_evaluations_table(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    color: bool,
    spin: bool = False,
) -> list[str]:
    if not evaluations:
        return []
    has_virial = any(
        isinstance(ev.get("metrics"), Mapping) and "virial_rmse" in ev["metrics"]
        for ev in evaluations
    )
    has_mforce = spin or any(
        isinstance(ev.get("metrics"), Mapping) and "mforce_rmse" in ev["metrics"]
        for ev in evaluations
    )
    headers = ["Gen", "Kind", "Dataset", "E_RMSE", "F_RMSE"]
    aligns = ["left", "left", "right", "right", "right"]
    if has_virial:
        headers.append("V_RMSE")
        aligns.append("right")
    if has_mforce:
        headers.append("MForce_RMSE")
        aligns.append("right")
    headers.extend(["Streak", "Prod"])
    aligns.extend(["right", "left"])

    rows: list[list[str]] = []
    for ev in evaluations:
        gen = int(ev.get("generation", 0))
        kind = str(ev.get("kind") or "")
        ds_cnt = ev.get("dataset_count")
        added = ev.get("added_count")
        if ds_cnt is not None and added is not None:
            ds_txt = f"{ds_cnt} (+{added})"
        elif ds_cnt is not None:
            ds_txt = str(ds_cnt)
        else:
            ds_txt = "-"
        metrics = ev.get("metrics") or {}
        row = [
            f"g{gen:03d}",
            kind,
            ds_txt,
            _fmt_float(metrics.get("energy_rmse")),
            _fmt_float(metrics.get("force_rmse")),
        ]
        if has_virial:
            row.append(_fmt_float(metrics.get("virial_rmse")))
        if has_mforce:
            row.append(_fmt_float(metrics.get("mforce_rmse")))
        streak = ev.get("streak")
        row.append(str(streak) if streak is not None else "-")
        prod = ev.get("production_ready")
        if prod is True:
            row.append(_style("yes", _GREEN, enabled=color))
        elif prod is False:
            row.append(_style("no", _DIM, enabled=color))
        else:
            row.append("-")
        rows.append(row)

    return _table_lines(headers, rows, aligns=aligns, color=color)


def _render_doctor(data: Mapping[str, Any], *, color: bool) -> str:
    ok = bool(data.get("ok", False))
    errs = int(data.get("error_count", 0))
    warns = int(data.get("warning_count", 0))
    checks = list(data.get("checks") or [])
    ok_cnt = sum(1 for c in checks if str(c.get("status", "")).lower() == "ok")

    badge = _badge("PASS" if ok else "FAIL", color_code=_GREEN if ok else _RED, enabled=color)
    lines = [f"{_section('NepTrain Doctor', color=color)}  {badge}"]
    if checks:
        name_w = max(len(str(c.get("name", ""))) for c in checks)
        lines.append("")
        for chk in checks:
            st = str(chk.get("status", "")).lower()
            name = str(chk.get("name", ""))
            detail = str(chk.get("detail", ""))
            if st == "ok":
                tag = _style("[ OK ]", _GREEN, enabled=color)
            elif st in {"warning", "warn"}:
                tag = _style("[WARN]", _YELLOW, enabled=color)
            else:
                tag = _style("[FAIL]", _RED, _BOLD, enabled=color)
            lines.append(f"  {tag}  {name.ljust(name_w)}  {detail}")
    lines.append("")
    summary = f"Summary: {ok_cnt} ok, {warns} warning(s), {errs} error(s)"
    lines.append(_style(summary, _DIM if ok and warns == 0 else _BOLD, enabled=color))
    return "\n".join(lines)


def _brief_status_detail(value: Any) -> str:
    text = str(value or "")
    if text.startswith("TimeoutExpired:"):
        timeout = re.search(r"timed out after [\d.]+ seconds?$", text)
        if timeout:
            return f"Command {timeout.group()} (full reason: --json)"
    text = " ".join(text.split())
    return text if len(text) <= 180 else text[:156] + "… (full detail: --json)"


def _render_workflow_status(data: Mapping[str, Any], *, color: bool) -> str:
    wf_id = str(data.get("workflow_id") or "workflow")
    run_state = str(data.get("run_state") or "unknown")
    gen = data.get("generation")
    budget = data.get("sampling_budget")
    completed_gens = data.get("completed_generations")
    gen_str = (
        f"g{int(gen):03d} / {budget} ({completed_gens} completed)"
        if gen is not None and budget is not None
        else (f"g{int(gen):03d}" if gen is not None else None)
    )
    muted = data.get("muted_scenarios") or []
    if len(muted) > 3:
        muted_summary = f"{len(muted)} (full list: --json)"
    else:
        muted_summary = ", ".join(str(x) for x in muted) or None

    counts = sorted((data.get("task_counts") or {}).items())
    is_spin = bool(data.get("spin", False))
    lines = [
        f"{_section(f'NepTrain Workflow · {wf_id}', color=color)}  {_state_badge(run_state, enabled=color)}"
    ]
    lines.extend(
        _kv_lines(
            [
                ("Mode", "spin" if is_spin else None),
                ("Generation", gen_str),
                ("Stage", data.get("current_stage")),
                ("Tasks (cached)", ", ".join(f"{count} {state}" for state, count in counts) or None),
                ("Pause Reason", data.get("pause_reason")),
                ("Reason", _brief_status_detail(data.get("reason")) or None),
                ("Latest Model", data.get("latest_model") if run_state == "completed" else None),
                ("Muted Scenarios", muted_summary),
            ],
            color=color,
        )
    )

    evals = list(data.get("recent_evaluations") or [])
    if evals:
        lines.append("")
        lines.append(_section("Evaluations (latest)", color=color))
        lines.extend(_format_evaluations_table(evals[-1:], color=color, spin=is_spin))

    jobs = list(data.get("active_jobs") or [])
    if jobs:
        lines.append("")
        lines.append(_section("Active Jobs", color=color))
        headers = ["Stage", "Task", "Target", "JobID", "Status", "Tier", "Detail"]
        rows = []
        if len(jobs) > 12:
            jobs.sort(key=lambda j: (not str(j.get("status", "")).startswith("failed"), bool(j.get("collected"))))
            lines.append(f"  Showing 12 of {len(jobs)} tasks (full list: --jobs --json)")
        for job in jobs[:12]:
            st = str(job.get("status") or "")
            if st == "completed":
                st_txt = _style(st, _GREEN, enabled=color)
            elif st in {"running", "submitting"}:
                st_txt = _style(st, _CYAN, enabled=color)
            elif st.startswith("failed"):
                st_txt = _style(st, _RED, enabled=color)
            else:
                st_txt = _style(st, _YELLOW, enabled=color)
            rows.append(
                [
                    f"g{int(job.get('generation', 0)):03d}:{job.get('stage', '')}",
                    str(job.get("display_name") or job.get("item_id") or ""),
                    str(job.get("target") or ""),
                    str(job.get("job_id") if job.get("job_id") is not None else "-"),
                    st_txt,
                    str(job.get("memory_tier", 0)),
                    _brief_status_detail(job.get("detail")),
                ]
            )
        lines.extend(_table_lines(headers, rows, aligns=["left", "left", "left", "left", "left", "right", "left"], color=color))

    actions = list(data.get("next_actions") or [])
    if actions:
        lines.append("")
        lines.append(_section("Next Steps", color=color))
        for act in actions:
            lines.append(f"  {_style('$', _DIM, enabled=color)} {act}")

    if data.get("config_error"):
        lines.append(f"Invalid project draft: {data['config_error']}")
    for problem in data.get("verification_errors", ()):
        lines.append(f"Artifact verification failed: {problem}")
    if data.get("show_history"):
        for item in data.get("recent_evaluations", ()):
            lines.append(f"g{item['generation']:03d}: {item['metrics']}")
    return "\n".join(lines)


def _render_workflow_lifecycle(data: Mapping[str, Any], *, color: bool) -> str:
    wf_id = str(data.get("workflow_id") or "workflow")
    action = str(data.get("action") or "workflow")
    run_state = str(data.get("run_state") or "unknown")
    gen = data.get("generation")
    gen_txt = f"g{int(gen):03d}" if gen is not None else None

    lines = [
        f"{_section(f'NepTrain Workflow · {wf_id}', color=color)}  "
        f"{_style(action, _DIM, enabled=color)}  {_state_badge(run_state, enabled=color)}"
    ]
    lines.extend(
        _kv_lines(
            [
                ("Root", data.get("root")),
                ("Generation", gen_txt),
                ("Stage", data.get("stage")),
                ("History", data.get("archive")),
                ("Controller PID", data.get("controller_pid")),
                ("Detail", data.get("detail")),
            ],
            color=color,
        )
    )

    changes = list(data.get("config_changes") or [])
    if changes:
        lines.append("")
        lines.append(_section("Config Changes", color=color))
        for ch in changes:
            if isinstance(ch, Mapping):
                path = ch.get("path") or ch.get("field") or "?"
                old = ch.get("before", ch.get("old"))
                new = ch.get("after", ch.get("new"))
                lines.append(f"  - {path}: {old!r} -> {new!r}")
            else:
                lines.append(f"  - {ch}")

    root = data.get("root")
    if root and action == "prepare":
        lines.append("")
        lines.append(_section("Next Steps", color=color))
        lines.append(f"  {_style('$', _DIM, enabled=color)} neptrain workflow run {shlex.quote(str(root))}")
    elif root and action in {"start", "resume"} and run_state == "running" and data.get("controller_pid"):
        lines.append("")
        lines.append(_section("Monitor", color=color))
        lines.append(f"  {_style('$', _DIM, enabled=color)} neptrain workflow status {shlex.quote(str(root))} --jobs")

    if initial := data.get("initial_sampling"):
        if "generation_budget" in initial:
            lines.append(f"Sampling generation budget: {initial['generation_budget']}")
        for stage, target in initial.get("targets", {}).items():
            lines.append(f"  {stage} target: {target}")
        for note in initial.get("notes", []):
            lines.append(f"  Check template: {note}")
        for template in initial.get("templates", []):
            lines.append(f"  MD template: {template}")
        for element, path in initial.get("resources", {}).items():
            lines.append(f"  {element} → {path}")
        lines.append(f"First wave: {initial['trajectories']} trajectories; selection budget "
                     f"{initial['max_selected']} + {initial['max_extra_selected']} extra.")
    preview = data.get("sampling_preview", ())
    for attempt in preview[:12]:
        lines.append(f"{attempt['route']} / {attempt['structure']} / {attempt['temperature']:g} K / "
                     f"{attempt['steps']} steps / replica {attempt['replica']} / {attempt['target']}")
    if len(preview) > 12:
        lines.append(f"  {len(preview) - 12} more trajectories (--json for the full plan)")
    return "\n".join(lines)


def _render_workflow_init(data: Mapping[str, Any], *, color: bool) -> str:
    proj = data.get("project")
    lines = [
        f"{_section('NepTrain Project Initialized', color=color)}  {_badge('OK', color_code=_GREEN, enabled=color)}"
    ]
    lines.extend(_kv_lines([("Project", proj)], color=color))
    if proj:
        lines.append("")
        lines.append(_section("Next Steps", color=color))
        lines.extend(f"  {hint}" for hint in data.get("pending_inputs", []))
        lines.append(f"  {_style('$', _DIM, enabled=color)} neptrain workflow run {shlex.quote(str(proj))}")
    return "\n".join(lines)


def _render_smoke(data: Mapping[str, Any], *, color: bool) -> str:
    ok = bool(data.get("ok", False))
    result = data.get("result") or {}
    status = data.get("status") or {}
    badge = _badge("PASS" if ok else "FAIL", color_code=_GREEN if ok else _RED, enabled=color)

    lines = [f"{_section('NepTrain Smoke Verification', color=color)}  {badge}"]
    lines.extend(
        _kv_lines(
            [
                ("Workflow Dir", data.get("workflow_dir")),
                ("State", result.get("run_state") or status.get("run_state")),
                ("Generations", status.get("completed_generations")),
                ("Detail", result.get("detail") or status.get("reason")),
                ("Latest Model", status.get("latest_model")),
                ("Latest Train", status.get("latest_train")),
            ],
            color=color,
        )
    )
    evals = list(status.get("recent_evaluations") or [])
    if evals:
        lines.append("")
        lines.append(_section("Evaluations", color=color))
        lines.extend(_format_evaluations_table(evals, color=color, spin=bool(status.get("spin", False))))
    return "\n".join(lines)


def _render_manual_task(data: Mapping[str, Any], *, color: bool) -> str:
    kind = str(data.get("kind") or "task").upper()
    state = str(data.get("state") or "unknown")
    lines = [
        f"{_section(f'NepTrain {kind}', color=color)}  {_state_badge(state, enabled=color)}"
    ]
    rows: list[tuple[str, Any]] = [
        ("Operation", data.get("operation_id")),
        ("Output", data.get("output_path")),
        ("Workdir", data.get("workdir")),
        ("Detail", data.get("detail")),
    ]
    metrics = data.get("metrics")
    if isinstance(metrics, Mapping):
        for k, v in metrics.items():
            label = str(k).replace("_", " ").capitalize()
            rows.append((label, _fmt_float(v) if isinstance(v, float) else v))
    lines.extend(_kv_lines(rows, color=color))
    if state == "running" and data.get("workdir"):
        lines.append("")
        lines.append(_section("Monitor", color=color))
        lines.append(f"  {_style('$', _DIM, enabled=color)} neptrain task status {data['workdir']}")
        lines.append(f"  {_style('$', _DIM, enabled=color)} neptrain task wait {data['workdir']}")
    return "\n".join(lines)


def _render_task_logs(data: Mapping[str, Any], *, color: bool) -> str:
    logs = str(data.get("logs") or "")
    if not logs.strip():
        return _style("(no log output yet)", _DIM, enabled=color)
    return logs.rstrip("\n")


def _render_select(data: Mapping[str, Any], *, color: bool) -> str:
    sel = int(data.get("selected_count", 0))
    cand = int(data.get("candidate_count", 0))
    conv = bool(data.get("novelty_converged", False))
    badge = _badge(
        "CONVERGED" if conv else f"{sel}/{cand} SELECTED",
        color_code=_GREEN if conv else _CYAN,
        enabled=color,
    )
    lines = [f"{_section('NepTrain Select', color=color)}  {badge}"]
    lines.extend(
        _kv_lines(
            [
                ("Candidates", cand),
                ("Eligible", data.get("eligible_count")),
                ("References", data.get("reference_count")),
                ("Selected", sel),
                ("Novelty Threshold", _fmt_float(data.get("novelty_threshold"))),
                ("Max Novelty", _fmt_float(data.get("max_novelty"))),
                ("Remaining Novelty", _fmt_float(data.get("remaining_novelty"))),
                ("Reduction", data.get("reduction")),
            ],
            color=color,
        )
    )
    g_counts = data.get("group_counts") or {}
    g_quotas = data.get("group_quotas") or {}
    g_sel = data.get("group_selected") or {}
    if isinstance(g_counts, Mapping) and len(g_counts) > 1:
        lines.append("")
        lines.append(_section("Element Groups", color=color))
        rows = [
            [
                str(group),
                str(g_counts.get(group, 0)),
                str(g_quotas.get(group, "-")),
                str(g_sel.get(group, 0)),
            ]
            for group in sorted(g_counts)
        ]
        lines.extend(
            _table_lines(
                ["Elements", "Candidates", "Quota", "Selected"],
                rows,
                aligns=["left", "right", "right", "right"],
                color=color,
            )
        )
    return "\n".join(lines)


def _render_perturb(data: Mapping[str, Any], *, color: bool) -> str:
    cnt = data.get("generated_count", 0)
    lines = [
        f"{_section('NepTrain Perturb', color=color)}  {_badge(f'{cnt} GENERATED', color_code=_GREEN, enabled=color)}"
    ]
    lines.extend(_kv_lines([("Output", data.get("output")), ("Structures", cnt)], color=color))
    return "\n".join(lines)


def _render_resources_pin(data: Mapping[str, Any], *, color: bool) -> str:
    backend = str(data.get("backend") or "dft").upper()
    elements = list(data.get("elements") or [])
    lines = [
        f"{_section(f'Pinned {backend} Resources', color=color)}  "
        f"{_badge(f'{len(elements)} ELEMENT(S)', color_code=_GREEN, enabled=color)}"
    ]
    lines.extend(
        _kv_lines(
            [
                ("Output", data.get("output")),
                ("Elements", ", ".join(str(e) for e in elements)),
            ],
            color=color,
        )
    )
    manifest = data.get("manifest") or {}
    elem_map = manifest.get("elements") if isinstance(manifest, Mapping) else None
    if isinstance(elem_map, Mapping) and elem_map:
        lines.append("")
        rows = []
        for elem in sorted(elem_map):
            entry = elem_map[elem]
            if isinstance(entry, Mapping):
                path = entry.get("path") or entry.get("upf") or ""
                extra = entry.get("titel") or entry.get("orb") or ""
                sha = str(entry.get("sha256") or entry.get("upf_sha256") or "")[:12]
                rows.append([str(elem), str(path), sha or "-", str(extra)])
        if rows:
            lines.extend(_table_lines(["Element", "Resource", "SHA256", "Detail"], rows, color=color))
    return "\n".join(lines)


def _render_generic(payload: Any, *, color: bool) -> str:
    if isinstance(payload, Mapping):
        rows = []
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                v_str = json.dumps(v, ensure_ascii=False)
            else:
                v_str = v
            rows.append((str(k).replace("_", " ").capitalize(), v_str))
        return "\n".join(_kv_lines(rows, color=color, indent=""))
    return str(payload)


_RENDERERS = {
    "doctor": _render_doctor,
    "workflow_status": _render_workflow_status,
    "workflow_lifecycle": _render_workflow_lifecycle,
    "workflow_init": _render_workflow_init,
    "smoke": _render_smoke,
    "manual_task": _render_manual_task,
    "task_logs": _render_task_logs,
    "select": _render_select,
    "perturb": _render_perturb,
    "resources_pin": _render_resources_pin,
}


def format_output(
    payload: Any,
    *,
    kind: str | None = None,
    as_json: bool = False,
    color: bool | None = None,
    stream: TextIO = sys.stdout,
) -> str:
    """Format a CLI command payload as either JSON or human-readable terminal text."""
    if as_json:
        return json.dumps(payload, indent=2, ensure_ascii=False)
    use_clr = _use_color(stream, color)
    if kind in _RENDERERS and isinstance(payload, Mapping):
        return _RENDERERS[kind](payload, color=use_clr)
    return _render_generic(payload, color=use_clr)


def format_error(
    message: str,
    *,
    as_json: bool = False,
    color: bool | None = None,
    stream: TextIO = sys.stderr,
) -> str:
    if as_json:
        return json.dumps({"ok": False, "error": message}, ensure_ascii=False)
    use_clr = _use_color(stream, color)
    prefix = _style("Error:", _BOLD, _RED, enabled=use_clr)
    return f"{prefix} {message}"
