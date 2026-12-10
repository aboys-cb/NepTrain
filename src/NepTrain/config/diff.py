"""Clean, permissive cross-generation config diffing.

Committed generations are immutable (each keeps its own ``config.yaml``).
Editing ``project.yaml`` while paused or stopped freely applies to future or
restarted stages; only DFT labeling-protocol edits after labels already exist
require explicit confirmation (``--allow-protocol-change``) so incompatible
DFT energies are never silently mixed into one training set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from NepTrain.runtime.content_addressing import file_sha256
from .schema import ConfigError, ProjectConfig


_DFT_PROTOCOL_FIELDS = frozenset(
    {
        "labeling.backend",
        "labeling.input_path",
        "labeling.resource_path",
        "labeling.resources",
        "labeling.potcar_manifest_path",
        "labeling.resource_manifest_path",
        "labeling.content_hashes",
        "labeling.kpoint_mode",
        "labeling.kpoints",
        "labeling.kspacing",
        "labeling.gamma_centered",
        "labeling.hubbard",
        "labeling.constrained_elements",
    }
)


def config_with_content_hashes(
    cfg_dict: Mapping[str, Any], base_dir: str | Path
) -> dict[str, Any]:
    """Attach SHA-256 digests of labeling input/manifest files for protocol-change auditing."""
    root = Path(base_dir).expanduser().resolve()
    copy = dict(cfg_dict)
    labeling = dict(copy.get("labeling") or {})
    hashes: dict[str, str] = {}
    for key in ("input_path", "potcar_manifest_path", "resource_manifest_path"):
        raw = labeling.get(key)
        if not raw or raw == "auto":
            continue
        path = Path(str(raw)).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
        if path.is_file():
            hashes[key] = file_sha256(path)
    labeling["content_hashes"] = hashes
    copy["labeling"] = labeling
    return copy

_SECRET_PREFIXES = ("notifications.feishu.webhook", "notifications.feishu.secret")


@dataclass(frozen=True)
class ConfigChange:
    field: str
    before: Any
    after: Any
    protocol_sensitive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "before": self.before,
            "after": self.after,
            "protocol_sensitive": self.protocol_sensitive,
        }


@dataclass(frozen=True)
class ConfigDiffReport:
    changes: tuple[ConfigChange, ...] = ()
    protocol_changes: tuple[ConfigChange, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.changes)

    def to_list(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self.changes]


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
        return out
    return {prefix: value}


def _redact(field: str, value: Any) -> Any:
    if field in _SECRET_PREFIXES or ".environment." in field:
        return "[redacted]" if value else value
    return value


def review_config_changes(
    before: ProjectConfig | Mapping[str, Any],
    after: ProjectConfig | Mapping[str, Any],
    *,
    has_committed_labels: bool = False,
    allow_protocol_change: bool = False,
) -> ConfigDiffReport:
    """Compare previous effective config against edited project.yaml."""
    old_map = _flatten(before.to_dict() if isinstance(before, ProjectConfig) else before)
    new_map = _flatten(after.to_dict() if isinstance(after, ProjectConfig) else after)
    all_keys = sorted(set(old_map) | set(new_map))
    changes: list[ConfigChange] = []
    protocol: list[ConfigChange] = []
    for key in all_keys:
        if old_map.get(key) == new_map.get(key):
            continue
        is_protocol = any(
            key == p or key.startswith(p + ".") for p in _DFT_PROTOCOL_FIELDS
        )
        entry = ConfigChange(
            field=key,
            before=_redact(key, old_map.get(key)),
            after=_redact(key, new_map.get(key)),
            protocol_sensitive=is_protocol,
        )
        changes.append(entry)
        if is_protocol:
            protocol.append(entry)
    if has_committed_labels and protocol and not allow_protocol_change:
        fields = ", ".join(c.field for c in protocol)
        raise ConfigError(
            f"DFT labeling protocol changed after labels were already committed ({fields}). "
            "Mixing incompatible DFT energies can corrupt the training set; pass "
            "--allow-protocol-change if this change is intentional."
        )
    return ConfigDiffReport(changes=tuple(changes), protocol_changes=tuple(protocol))
