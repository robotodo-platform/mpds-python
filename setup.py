# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import sys

from Cython.Build import cythonize
from Cython.Build.Dependencies import default_create_extension
from setuptools import Extension, setup


def create_extension(template, options):
    if sys.platform.startswith("linux"):
        depth = options["name"].count(".") - 1
        options["runtime_library_dirs"] = ["$ORIGIN/" + "../" * depth + "_runtime/lib"]
    return default_create_extension(template, options)


runtime_files = (
    [
        path.relative_to(Path("packages/mpds")).as_posix()
        for path in Path("packages/mpds/_runtime").rglob("*")
        if path.is_file()
    ]
    if os.environ.get("CIBUILDWHEEL")
    else []
)


setup(
    options={"build": {"build_base": "build/setuptools"}},
    package_data={
        "mpds": [
            "_core/*.pxd",
            "_core/*/*.pxd",
            "_core/*.hpp",
            "codecs/data_python/*.hpp",
            *runtime_files,
        ],
    },
    ext_modules=cythonize(
        Extension(
            "*",
            ["packages/mpds/**/*.py"],
            language="c++",
            include_dirs=["packages", "packages/mpds", "packages/mpds/codecs"],
            libraries=["mpds_core"],
            define_macros=[("Py_LIMITED_API", "0x030A0000")],
            py_limited_api=True,
        ),
        exclude=["packages/mpds/**/__init__.py", "packages/mpds/_tests/**/*.py"],
        include_path=["packages"],
        build_dir="build/cython",
        create_extension=create_extension,
    ),
)
