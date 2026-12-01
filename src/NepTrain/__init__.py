"""NepTrain package metadata and public exception base."""

from importlib.metadata import PackageNotFoundError, version


try:
    __version__ = version("NepTrain")
except PackageNotFoundError:
    __version__ = "0+unknown"


class NepTrainError(Exception):
    """Base class for domain errors that can be reported directly to a user."""


__all__ = ["NepTrainError", "__version__"]
