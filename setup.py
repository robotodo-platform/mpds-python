# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import shutil
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


prefix = Path(sys.base_prefix)
include_dir = prefix / ("Library/include" if os.name == "nt" else "include")
library_dir = prefix / ("Library/lib" if os.name == "nt" else "lib")
if os.name == "nt":
    native_library = prefix / "Library/bin/mpds_core.dll"
else:
    native_library = library_dir / (
        "libmpds_core.dylib" if sys.platform == "darwin" else "libmpds_core.so"
    )

if not native_library.is_file():
    raise FileNotFoundError(native_library)


def extension(name, *sources):
    origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
    relative = origin + "/.." * (name.count(".") - 1)
    return Extension(
        name,
        [f"packages/{name.replace('.', '/')}.py", *sources],
        language="c++",
        include_dirs=[str(include_dir), "packages/mpds", "packages/mpds/codecs"],
        library_dirs=[str(library_dir)],
        libraries=["mpds_core"],
        extra_compile_args=["/std:c++20" if os.name == "nt" else "-std=c++20"],
        extra_link_args=[] if os.name == "nt" else [
            f"-Wl,-rpath,{relative}", f"-Wl,-rpath,{relative}/lib"
        ],
    )


class BuildExt(build_ext):
    def build_extensions(self):
        # Conda's Python SDK injects an absolute runtime search path.
        # Wheels must use the bundled library instead.
        if os.name != "nt":
            for name in ("linker_so", "linker_so_cxx"):
                command = getattr(self.compiler, name, None)
                if command is not None:
                    command[:] = [
                        arg for arg in command if arg != f"-Wl,-rpath,{library_dir}"
                    ]
        super().build_extensions()

    def run(self):
        super().run()
        destinations = {
            Path(self.get_ext_fullpath(ext.name)).parents[
                0 if os.name == "nt" else ext.name.count(".") - 1
            ]
            for ext in self.extensions
        }
        for destination in destinations:
            shutil.copy2(native_library, destination / native_library.name)


setup(
    cmdclass={"build_ext": BuildExt},
    options={"egg_info": {"egg_base": "build"}},
    ext_modules=cythonize(
        [
            extension("mpds.device"),
            extension("mpds.datatypes.tensor"),
            extension("mpds.datatypes.image"),
            extension("mpds.dataset"),
            extension("mpds.codecs.common", "packages/mpds/codecs/data_python/adapter.cpp"),
        ],
        build_dir="build/cython",
        include_path=["packages"],
    ),
)
