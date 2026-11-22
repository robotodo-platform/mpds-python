# Distribution and development: native build artifacts

## Repository and dependency boundary

`mpds-core`, `mpds-python`, and `mpds-python-gst` are independent
Git-backed projects. The `../mpds-core` dependency in `pixi.toml` is a
temporary local development arrangement, **not** a release requirement or
permanent repository layout. TODO: switch the core dependency to Git-backed
resolution so building and publishing `mpds-python` does not require adjacent
source directories. CI and PyPI publishing workflows are removed until the
cross-project build and packaging process is streamlined.

The regular `pixi run build` task builds in an isolated Python build environment
and installs the package into the Pixi environment. Cython-generated C++ goes
under `build/cython/`, with other intermediate build files under `build/`.
This does not describe editable or explicit in-place builds, whose outputs are
covered below.

## Native artifacts beside the source

Editable installs (`pip install -e .`) and explicit `build_ext --inplace` builds
place compiled extensions beside the Python/Cython sources. On Linux these are
`packages/mpds/{dataset,device}.cpython-*.so`,
`packages/mpds/datatypes/{image,tensor}.cpython-*.so` and
`packages/mpds/codecs/common.cpython-*.so`. The custom `BuildExt` in `setup.py`
also copies `libmpds_core.so` into `packages/mpds/` so the extensions can resolve
their native dependency. macOS uses extension `.so` files and
`libmpds_core.dylib`; Windows uses `.pyd` extensions and `mpds_core.dll` (also
copied beside the codec extension).

These are generated, environment-specific binaries, not source files or release
artifacts to commit. `.gitignore` already ignores `*.so`; ignoring a file does
not remove it. Editable mode does not automatically recompile native changes:
repeat the editable install after changing `.pyx`, Cython-compiled `.py`, `.pxd`,
or C++ sources, or after rebuilding `mpds-core`. Rebuild when switching Python
versions or native ABIs as well.

An old extension can shadow its `.py` source (including `dataset.py`), and
switching to a regular install does not clean earlier in-place outputs. Before
switching workflows or checking a distribution, close Python sessions using the
bindings and remove those outputs. From the repository root, preview the files:

```sh
find packages/mpds -type f \( -name '*.so' -o -name '*.pyd' -o -name 'libmpds_core.dylib' -o -name 'mpds_core.dll' \) -print
```

After reviewing that list, remove them and rebuild using the regular workflow:

```sh
find packages/mpds -type f \( -name '*.so' -o -name '*.pyd' -o -name 'libmpds_core.dylib' -o -name 'mpds_core.dll' \) -delete
pixi run build
```

To continue editable development instead, run
`python -m pip install -e . ../mpds-python-gst` in the environment containing
`mpds-core`. Removing `build/` alone does not
remove in-place binaries. Removing in-place binaries breaks editable native
imports until they are rebuilt.

Check import locations in the intended environment, especially when an IDE or
`PYTHONPATH` adds `packages/` to the import path:

```sh
pixi run python -c "import mpds, mpds.dataset; print(mpds.__file__); print(mpds.dataset.__file__)"
```

For distribution validation, build a wheel with
`pixi run python -m pip wheel --no-deps --wheel-dir dist .`, then install that
wheel in a fresh environment and check imports outside the checkout without
`packages/` on `PYTHONPATH`. Validate the installed wheel's bundled native
libraries; an import satisfied by editable source-tree binaries does not verify
the distribution.


## Optional runtime providers

Before importing compiled extensions, MPDS activates providers registered in
`mpds.runtime.v1`. The companion registers `gstreamer = mpds_gst:load` and
owns `mpds_gst/lib`, including for editable installs. Providers must not import
MPDS from their activation hook and must make repeated activation harmless.
With no provider installed, normal system-library resolution applies.

Native runtimes cannot be safely switched after loading; restart Python after
upgrading or repairing the runtime.
