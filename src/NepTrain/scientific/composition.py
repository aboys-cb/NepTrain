"""Chemical composition normalization (supports both symbol lists and formula strings)."""

from __future__ import annotations

from collections import Counter
from math import gcd
from typing import Iterable

from ase.formula import Formula


def reduced_composition(symbols: Iterable[str] | str) -> str:
    """Return canonical reduced alphabetical composition (e.g. ``['Fe','Fe','Ni','Ni']`` or ``'Fe2Ni2'`` -> ``'FeNi'``)."""
    if isinstance(symbols, str):
        counts = Counter(Formula(symbols.strip()).count())
    else:
        counts = Counter(str(s) for s in symbols)
    if not counts:
        return ""
    divisor = 0
    for count in counts.values():
        divisor = gcd(divisor, count)
    divisor = max(divisor, 1)
    parts = []
    for element in sorted(counts):
        reduced = counts[element] // divisor
        parts.append(element if reduced == 1 else f"{element}{reduced}")
    return "".join(parts)


__all__ = ["reduced_composition"]
