# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
from pathlib import Path

from Cython.Build import cythonize
from Cython.Build.Dependencies import default_create_extension
from setuptools import Extension, setup


def create_extension(template, options):
    if sys.platform.startswith("linux"):
        depth = options["name"].count(".") - 1
        options["runtime_library_dirs"] = ["$ORIGIN/" + "../" * depth + "_runtime/lib"]
    return default_create_extension(template, options)


portable_wheel = bool(os.environ.get("CIBUILDWHEEL")) and sys.platform.startswith("linux")

runtime_files = []
if portable_wheel:
    runtime_root = Path("packages/mpds/_runtime")
    for directory in ("lib", "libexec", "share"):
        for path in (runtime_root / directory).rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            if path.parent == runtime_root / "lib" and ".so" in path.name:
                soname = subprocess.run(
                    ["patchelf", "--print-soname", str(path)],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                if soname and (path.parent / soname).exists():
                    path = path.with_name(soname)
            runtime_files.append(path.relative_to(runtime_root.parent).as_posix())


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
