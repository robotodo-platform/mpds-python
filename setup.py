# SPDX-License-Identifier: Apache-2.0
import json
import os
import shutil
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


def stage_runtime(
    prefix=Path("/pixi"),
    target=Path("packages/mpds/_runtime"),
):
    """Vendor native files owned by the installed portable Conda packages."""
    shutil.rmtree(target, ignore_errors=True)

    for name in ("mpds-gst", "mpds-core"):
        manifests = list((prefix / "conda-meta").glob(f"{name}-*.json"))
        if len(manifests) != 1:
            raise RuntimeError(f"Expected one installed {name} Conda package in {prefix}")

        metadata = json.loads(manifests[0].read_text(encoding="utf-8"))
        for entry in metadata["paths_data"]["paths"]:
            relative = Path(entry["_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid Conda package path: {relative}")
            parts = relative.parts
            if parts[0] == "lib":
                include = (
                    (
                        ".so" in relative.name
                        and not any(part.startswith("python") for part in parts[1:-1])
                    )
                    or (
                        parts[1:2] == ("girepository-1.0",)
                        and relative.suffix == ".typelib"
                    )
                )
            elif parts[:2] == ("libexec", "gstreamer-1.0"):
                include = True
            else:
                include = parts[:2] in (
                    ("share", "licenses"),
                    ("share", "gstreamer-1.0"),
                    ("share", "glib-2.0"),
                    ("share", "fontconfig"),
                )
            if not include:
                continue
            source = prefix / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    if not (target / "lib/libmpds_core.so").is_file():
        raise RuntimeError("The portable Conda installation lacks libmpds_core.so")


portable_wheel = bool(os.environ.get("CIBUILDWHEEL")) and sys.platform.startswith("linux")

if portable_wheel:
    stage_runtime()


runtime_files = (
    [
        path.relative_to(Path("packages/mpds")).as_posix()
        for path in Path("packages/mpds/_runtime").rglob("*")
        if path.is_file()
    ]
    if portable_wheel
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
