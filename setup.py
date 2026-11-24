# SPDX-License-Identifier: Apache-2.0
import sys

from Cython.Build import cythonize
from Cython.Build.Dependencies import default_create_extension
from setuptools import Extension, setup


def create_extension(template, options):
    if sys.platform.startswith("linux"):
        depth = options["name"].count(".") - 1
        options["runtime_library_dirs"] = ["$ORIGIN/" + "../" * depth + "_gst/lib"]
    return default_create_extension(template, options)


setup(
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
        build_dir="build/cython",
        create_extension=create_extension,
    ),
)
