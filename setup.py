import os
from pathlib import Path
import shutil
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


prefix = os.environ.get("CONDA_PREFIX")
if not prefix:
    raise RuntimeError("Build mpds in the Pixi environment")

prefix = Path(prefix)
origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
if os.name == "nt":
    library_dir = prefix / "Library/lib"
    native_library = prefix / "Library/bin/mpds_core.dll"
    compile_args = ["/std:c++20"]
else:
    library_dir = prefix / "lib"
    native_library = library_dir / ("libmpds_core.dylib" if sys.platform == "darwin" else "libmpds_core.so")
    compile_args = ["-std=c++20"]


def native_extension(name, source, extra_sources=()):
    nested = name.count(".") > 1
    relative = f"{origin}/.." if nested else origin
    link_args = [] if os.name == "nt" else [
        f"-Wl,-rpath,{relative}", f"-Wl,-rpath,{relative}/lib"
    ]
    return Extension(
        name,
        sources=[str(source), *extra_sources],
        depends=["packages/mpds/python.hpp"] + (
            ["packages/mpds/codecs/data_python/adapter.hpp"] if extra_sources else []
        ),
        language="c++",
        include_dirs=[str(prefix / "include"), "packages/mpds", "packages/mpds/codecs"],
        library_dirs=[str(library_dir)],
        libraries=["mpds_core"],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


class BuildExt(build_ext):
    def run(self):
        super().run()
        if not native_library.is_file():
            raise FileNotFoundError(native_library)
        destinations = {
            Path(self.get_ext_fullpath(name)).parent
            for name in ("mpds.datatypes", "mpds.dataset", "mpds.codecs._native")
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
            native_extension("mpds.datatypes", "packages/mpds/datatypes.pyx"),
            native_extension("mpds.dataset", "packages/mpds/dataset.pyx"),
            native_extension(
                "mpds.codecs._native",
                "packages/mpds/codecs/_native.pyx",
                ["packages/mpds/codecs/data_python/adapter.cpp"],
            ),
        ],
        build_dir="build/cython",
        compiler_directives={"language_level": 3},
    ),
)
