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
if os.name == "nt":
    library_dir = prefix / "Library/lib"
    native_library = prefix / "Library/bin/mpds_core.dll"
    compile_args = ["/std:c++20"]
    link_args = []
else:
    library_dir = prefix / "lib"
    native_library = library_dir / ("libmpds_core.dylib" if sys.platform == "darwin" else "libmpds_core.so")
    origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
    compile_args = ["-std=c++20"]
    link_args = [f"-Wl,-rpath,{origin}", f"-Wl,-rpath,{origin}/lib"]


def native_extension(name, source):
    return Extension(
        name,
        sources=[str(source), "packages/mpds/codecs/data_python/adapter.cpp"],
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
        destination = Path(self.get_ext_fullpath("mpds.dataset.dataset")).parent
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(native_library, destination / native_library.name)


setup(
    cmdclass={"build_ext": BuildExt},
    options={"egg_info": {"egg_base": "build"}},
    ext_modules=cythonize(
        [native_extension("mpds.dataset.dataset", "packages/mpds/dataset/dataset.pyx")],
        build_dir="build/cython",
        compiler_directives={"language_level": 3},
    ),
)
