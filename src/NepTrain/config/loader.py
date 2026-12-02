"""Round-trip YAML loader/saver that preserves user comments and formatting."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from NepTrain.runtime.persistence import atomic_write_text
from .schema import ConfigError, ProjectConfig, resolve_project_paths


def _rt_yaml() -> YAML:
    yaml = YAML(typ="rt")
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.preserve_quotes = True
    return yaml


def _plain_python(value: Any) -> Any:
    """Convert ruamel.yaml CommentedMap/CommentedSeq/Scalar* cleanly to builtins."""
    if isinstance(value, Mapping):
        return {str(k): _plain_python(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain_python(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    return value


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise ConfigError(f"configuration file does not exist: {file_path}")
    try:
        loaded = _rt_yaml().load(file_path.read_text(encoding="utf-8"))
    except (OSError, YAMLError) as error:
        raise ConfigError(f"cannot read YAML configuration {file_path}: {error}") from error
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"configuration file must contain a YAML mapping: {file_path}")
    return _plain_python(loaded)


def load_project_config(
    path: str | Path, *, resolve_paths: bool = True
) -> ProjectConfig:
    """Load, validate, and optionally resolve paths for a NepTrain project.yaml."""
    file_path = Path(path).expanduser().resolve()
    raw = load_yaml_mapping(file_path)
    config = ProjectConfig.from_mapping(raw)
    return resolve_project_paths(config, file_path.parent) if resolve_paths else config


def save_project_config(config: ProjectConfig | Mapping[str, Any], path: str | Path) -> Path:
    """Write a project configuration atomically."""
    payload = config.to_dict() if isinstance(config, ProjectConfig) else dict(config)
    stream = StringIO()
    _rt_yaml().dump(payload, stream)
    return atomic_write_text(path, stream.getvalue())


def update_yaml_field_preserving_comments(
    path: str | Path,
    key_path: Sequence[str],
    new_value: Any,
) -> Path:
    """Edit one nested key in a YAML file in place while preserving comments."""
    file_path = Path(path).expanduser()
    yaml = _rt_yaml()
    try:
        doc = yaml.load(file_path.read_text(encoding="utf-8"))
    except (OSError, YAMLError) as error:
        raise ConfigError(f"cannot read YAML configuration {file_path}: {error}") from error
    if not isinstance(doc, Mapping):
        raise ConfigError(f"configuration file must contain a YAML mapping: {file_path}")
    cursor = doc
    for part in key_path[:-1]:
        if part not in cursor or cursor[part] is None:
            cursor[part] = {}
        cursor = cursor[part]
    cursor[key_path[-1]] = new_value
    stream = StringIO()
    yaml.dump(doc, stream)
    return atomic_write_text(file_path, stream.getvalue())
