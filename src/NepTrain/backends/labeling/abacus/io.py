"""Clean ABACUS INPUT parser (strips # and // comments, fails cleanly on missing files)."""

from __future__ import annotations

from pathlib import Path
import re


_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*?))?$")


def read_input_file(file_name: str | Path) -> dict[str, str]:
    path = Path(file_name)
    if not path.is_file():
        raise FileNotFoundError(f"ABACUS INPUT file does not exist: {path}")
    input_key: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            # Strip both '#' and ABACUS '//' comments.
            cleaned = raw_line.split("#", 1)[0].split("//", 1)[0].strip()
            if not cleaned or cleaned.split(maxsplit=1)[0].upper() == "INPUT_PARAMETERS":
                continue
            match = _LINE_RE.match(cleaned)
            if match:
                key, value = match.groups()
                input_key[key] = (value or "").strip()
    return input_key


__all__ = ["read_input_file"]
