# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import shutil
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


include_subdir = Path("Library/include" if os.name == "nt" else "include")
prefixes = [sys.prefix]
prefix = next(
    (
        Path(path)
        for path in prefixes
        if path and (Path(path) / include_subdir / "mpds/dataset.hpp").is_file()
    ),
    None,
)
if prefix is None:
    raise RuntimeError("Build mpds in an environment containing mpds-core")

origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
if os.name == "nt":
    library_dir = prefix / "Library/lib"
    native_library = prefix / "Library/bin/mpds_core.dll"
    compile_args = ["/std:c++20"]
else:
    library_dir = prefix / "lib"
    native_library = library_dir / (
        "libmpds_core.dylib" if sys.platform == "darwin" else "libmpds_core.so"
    )
    compile_args = ["-std=c++20"]


def native_extension(name, source, extra_sources=()):
    nested = name.count(".") > 1
    relative = f"{origin}/.." if nested else origin
    link_args = (
        []
        if os.name == "nt"
        else [f"-Wl,-rpath,{relative}", f"-Wl,-rpath,{relative}/lib"]
    )
    return Extension(
        name,
        sources=[str(source), *extra_sources],
        depends=["packages/mpds/_core/python.hpp"]
        + (
            ["packages/mpds/codecs/data_python/adapter.hpp"]
            if extra_sources
            else []
        ),
        language="c++",
        include_dirs=[
            str(prefix / include_subdir),
            "packages/mpds",
            "packages/mpds/codecs",
        ],
        library_dirs=[str(library_dir)],
        libraries=["mpds_core"],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


class BuildExt(build_ext):
    def build_extensions(self):
        if os.name != "nt":
            # Python SDKs can inject their own library directory into LDSHARED.
            # The wheel must resolve its bundled core through the relative
            # paths above, even on a machine with that build SDK installed.
            build_rpath = f"-Wl,-rpath,{library_dir}"
            for name in ("linker_so", "linker_so_cxx"):
                command = getattr(self.compiler, name, None)
                if command is not None:
                    setattr(
                        self.compiler,
                        name,
                        [
                            argument
                            for argument in command
                            if argument != build_rpath
                        ],
                    )
        super().build_extensions()

    def run(self):
        super().run()
        if not native_library.is_file():
            raise FileNotFoundError(native_library)
        destinations = {
            Path(self.get_ext_fullpath(name)).parent
            for name in (
                "mpds.datatypes.image",
                "mpds.datatypes.tensor",
                "mpds.device",
                "mpds.dataset",
                "mpds.codecs.common",
            )
        }
        if os.name != "nt":
            destinations = {Path(self.get_ext_fullpath("mpds.dataset")).parent}
        for destination in destinations:
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(native_library, destination / native_library.name)


setup(
    cmdclass={"build_ext": BuildExt},
    options={"egg_info": {"egg_base": "build"}},
    ext_modules=cythonize(
        [
            native_extension("mpds.device", "packages/mpds/device.py"),
            native_extension(
                "mpds.datatypes.tensor", "packages/mpds/datatypes/tensor.py"
            ),
            native_extension(
                "mpds.datatypes.image", "packages/mpds/datatypes/image.py"
            ),
            native_extension("mpds.dataset", "packages/mpds/dataset.py"),
            native_extension(
                "mpds.codecs.common",
                "packages/mpds/codecs/common.py",
                ["packages/mpds/codecs/data_python/adapter.cpp"],
            ),
        ],
        build_dir="build/cython",
        include_path=["packages"],
        compiler_directives={"language_level": 3},
    ),
)
