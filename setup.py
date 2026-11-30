# SPDX-License-Identifier: Apache-2.0
import os
import shutil
import subprocess
import sys
from pathlib import Path

from Cython.Build import cythonize
from Cython.Build.Dependencies import default_create_extension
from setuptools import Extension, setup
from setuptools.command.build_py import build_py


def create_extension(template, options):
    if runtime_prefix:
        depth = options["name"].count(".") - 1
        options["runtime_library_dirs"] = ["$ORIGIN/" + "../" * depth + "_runtime/lib"]
    return default_create_extension(template, options)


sdk_prefix = os.environ.get("MPDS_SDK_PREFIX")
runtime_prefix = os.environ.get("MPDS_RUNTIME_PREFIX")


class BuildPy(build_py):
    def run(self):
        super().run()
        if not runtime_prefix:
            return

        runtime = Path(runtime_prefix)
        target = Path(self.build_lib) / "mpds" / "_runtime"
        if target.exists():
            shutil.rmtree(target)
        for directory in ("lib", "libexec", "share"):
            for source in (runtime / directory).rglob("*"):
                if not source.is_file() or source.is_symlink():
                    continue
                destination = target / source.relative_to(runtime)
                if source.parent == runtime / "lib" and ".so" in source.name:
                    soname = subprocess.run(
                        ["patchelf", "--print-soname", str(source)],
                        capture_output=True,
                        text=True,
                    ).stdout.strip()
                    if soname and source.with_name(soname).exists():
                        destination = destination.with_name(soname)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                if directory == "lib" and os.access(source, os.X_OK):
                    subprocess.run(
                        ["strip", "--strip-debug", str(destination)], check=True
                    )


setup(
    options={
        "build": {"build_base": "build/setuptools"},
        "bdist_wheel": {"py_limited_api": "cp310"},
    },
    cmdclass={"build_py": BuildPy},
    package_data={
        "mpds": [
            "_core/*.pxd",
            "_core/*/*.pxd",
            "_core/*.hpp",
            "codecs/data_python/*.hpp",
        ],
    },
    ext_modules=cythonize(
        Extension(
            "*",
            ["packages/mpds/**/*.py"],
            language="c++",
            include_dirs=[
                "packages", "packages/mpds", "packages/mpds/codecs",
                *([str(Path(sdk_prefix) / "include")] if sdk_prefix else []),
            ],
            library_dirs=[str(Path(sdk_prefix) / "lib")] if sdk_prefix else [],
            libraries=["mpds_core"],
            extra_compile_args=[
                "/std:c++20" if sys.platform == "win32" else "-std=c++20"
            ],
            define_macros=[("Py_LIMITED_API", "0x030A0000")],
            py_limited_api=True,
        ),
        exclude=["packages/mpds/**/__init__.py", "packages/mpds/_tests/**/*.py"],
        include_path=["packages"],
        build_dir="build/cython",
        create_extension=create_extension,
    ),
)
