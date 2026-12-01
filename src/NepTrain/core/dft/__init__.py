"""DFT Adapter implementations used by :mod:`NepTrain.core.labeling`."""

from pathlib import Path


DEFAULT_INPUTS = {
    "vasp": Path(__file__).parent / "vasp" / "INCAR",
    "abacus": Path(__file__).parent / "abacus" / "INPUT",
}
