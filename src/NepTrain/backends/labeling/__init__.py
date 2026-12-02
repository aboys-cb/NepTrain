"""Labeling adapters (VASP, ABACUS, teacher models, toy)."""

from __future__ import annotations

from pathlib import Path

DEFAULT_INPUTS = {
    "vasp": Path(__file__).parent / "vasp" / "INCAR",
    "abacus": Path(__file__).parent / "abacus" / "INPUT",
}

__all__ = ["DEFAULT_INPUTS"]
