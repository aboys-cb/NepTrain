from __future__ import annotations

from pathlib import Path
import re
import shlex

import pytest

from NepTrain.cli import cli

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    ROOT / "README.md",
    ROOT / "README.zh-CN.md",
    *sorted((ROOT / "examples").rglob("README*.md")),
    *sorted((ROOT / "docs/source").rglob("*.md")),
)


def _bash_commands(text: str) -> list[str]:
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        logical = ""
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            logical += (" " if logical else "") + line.removesuffix("\\").strip()
            if raw_line.rstrip().endswith("\\"):
                continue
            if logical.startswith("neptrain "):
                commands.append(logical)
            logical = ""
    return commands


@pytest.fixture(scope="module")
def documented_parser():
    return cli._build_parser()


@pytest.mark.parametrize(
    "document", DOCUMENTS, ids=lambda path: str(path.relative_to(ROOT))
)
def test_documented_commands_parse(documented_parser, document):
    for command in _bash_commands(document.read_text(encoding="utf-8")):
        # shlex handles shell comments but does not run substitutions or commands.
        tokens = shlex.split(command, comments=True)
        try:
            documented_parser.parse_args(tokens[1:])
        except SystemExit as error:
            assert error.code == 0, f"{document.relative_to(ROOT)}: {command}"


def test_direct_vasp_examples_pin_the_potcar_manifest():
    for document in DOCUMENTS:
        for command in _bash_commands(document.read_text(encoding="utf-8")):
            if (
                "neptrain label " in command
                and "--backend vasp" in command
                and "--resources" in command
                and "--project" not in command
            ):
                assert "--potcar-manifest" in command, command
