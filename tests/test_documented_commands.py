from __future__ import annotations

from pathlib import Path
import re
import shlex

import pytest

from NepTrain.cli import cli
from NepTrain.config import CURRENT_SCHEMA_VERSION
from NepTrain.config.loader import load_project_config, load_yaml_mapping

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


def test_quickstarts_use_project_resource_discovery():
    for name in ("README.md", "README.zh-CN.md"):
        commands = _bash_commands((ROOT / name).read_text())
        assert any("workflow init --from" in cmd for cmd in commands)
        assert any("workflow run project.yaml" in cmd for cmd in commands)
        assert all("--potcar-manifest" not in cmd for cmd in commands)


def test_example_projects_declare_current_schema(tmp_path):
    projects = sorted((ROOT / "examples").rglob("project*.yaml"))
    for document in DOCUMENTS:
        for index, yaml in enumerate(re.findall(r"```yaml\n(.*?)```", document.read_text(), re.DOTALL)):
            if re.search(r"^schema_version:", yaml, re.MULTILINE):
                snippet = tmp_path / document.relative_to(ROOT) / f"{index}.yaml"
                snippet.parent.mkdir(parents=True, exist_ok=True)
                snippet.write_text(yaml)
                projects.append(snippet)
    for project in projects:
        assert load_yaml_mapping(project).get("schema_version") == CURRENT_SCHEMA_VERSION, project
        load_project_config(project)
