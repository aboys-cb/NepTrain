from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[
    Pybind11Extension(
        "NepTrain._xyz",
        ["native/extxyz/reader.cpp"],
        depends=["native/extxyz/fast_float.h"],
        cxx_std=11,
        optional=True,
    ),
])
