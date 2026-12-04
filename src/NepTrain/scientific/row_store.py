"""Temporary row-major descriptor files. Only the requested pages stay mapped."""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


@dataclass(slots=True)
class CandidateRecord:
    elements: tuple
    info: dict
    branch: tuple
    step: int


class DiskRows:
    ndim = 2

    def __init__(self, path, shape, dtype, indices=None):
        self.path = Path(path)
        self.file_shape = shape
        self.dtype = np.dtype(dtype)
        self.indices = indices
        self.shape = (len(indices) if indices is not None else shape[0], shape[1])

    def __len__(self):
        return self.shape[0]

    def subset(self, indices):
        rows = np.asarray(indices, dtype=np.intp)
        if self.indices is not None:
            rows = self.indices[rows]
        return DiskRows(self.path, self.file_shape, self.dtype, rows)

    def __getitem__(self, rows):
        if self.indices is not None:
            rows = self.indices[rows]
        if not all(self.file_shape):
            return np.empty(self.file_shape, self.dtype)[rows]
        mapped = np.memmap(self.path, dtype=self.dtype, mode="r", shape=self.file_shape)
        return np.array(mapped[rows], copy=True)

    @classmethod
    def write(cls, directory, blocks):
        width, dtype = None, None
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            total = 0
            for block in blocks:
                if block.ndim != 2 or not np.isfinite(block).all():
                    raise ValueError("descriptor blocks must be finite matrices")
                if block.dtype != np.float32:
                    block = np.asarray(block, dtype=np.float64)
                if width is not None and (
                    width != block.shape[1] or dtype != block.dtype
                ):
                    raise ValueError("descriptor block dimensions or dtype changed")
                width, dtype = block.shape[1], block.dtype
                block.tofile(stream)
                total += len(block)
            if width is None:
                raise ValueError("missing descriptor blocks")
            return cls(stream.name, (total, width), dtype)
