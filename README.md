# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisites: Pixi. Run commands from the repository root.

Set up and activate the portable development environment in `.pixi/envs/default/`
on Linux:

```sh
pixi install
pixi shell
```

Install `mpds` in editable mode with its test dependencies in the active environment (repeat after Cython changes):

```sh
pip install -e ".[test]"
```

Run the tests against the editable installation:

```sh
python -m pytest
```

The default Linux Pixi environment selects the portable `mpds-core` Conda
variant, resolved from the local `../mpds-core` path. That package consumes
`../mpds-gst` through its own local Conda dependency. Developers can opt into
conda-forge GStreamer using `pixi shell -e native` instead. The native environment
remains separate for development; portable wheel building uses `-e wheel`.

## Packaging

Linux wheels contain the portable `mpds-core` runtime bundle directly inside
`mpds/_runtime/`. This includes GStreamer 1.28.9, its codec plugins, the
matching plugin scanner, native dependencies and license notices. No separate
GStreamer wheel is required.

Both `mpds-python` and `mpds-core` Conda packages retain their native and
portable build variants. Portable is the default development environment for
`mpds-python` on Linux. The core package exports its bundled runtime from the
`mpds-gst` Conda dependency. The Python package selects the matching core
variant and pins its exact build for Conda runtime compatibility.

The Conda package reads Python runtime and build dependencies directly from
`pyproject.toml`. To build the default or portable Conda package into `dist/`:

```sh
pixi publish --path . --variant mpds_variant=default --target-dir dist
pixi publish --path . --variant mpds_variant=portable --build-string-prefix portable --target-dir dist
```

The `wheel` Pixi environment resolves the portable core and the local
`mpds-gst` Conda package before invoking `cibuildwheel`. Pixi builds any
missing local packages and can reuse existing cached artifacts.
The wheel build stages the runtime files owned by the installed `mpds-core`
and `mpds-gst` Conda packages from their standard prefix layout, compiles
the Cython extensions, performs standard `auditwheel repair`, and tests the
installed package. No separate runtime tarballs are stored or extracted.

On Linux x86-64, with Docker installed and the sibling `mpds-core` checkout
available for the current Pixi source dependency, run:

```sh
pixi run -e wheel wheel
```

The task builds a fresh sdist under `build/sdist/` and passes that sdist to
cibuildwheel, which writes the wheel under `dist/`. Pixi's lockfile pins the native packages;
`../mpds-gst/recipe.yaml` pins the Cerbero source revision. Local source paths
can later be replaced by published Conda dependencies without changing the
wheel packaging contract. Native AArch64 release validation remains pending.

`cibuildwheel` runs standard `auditwheel repair`, strict ABI checks, and
`python3 -m pytest --pyargs mpds mpds_generic` against the **installed wheel**.
It fails if the bundled runtime lacks required codec plugins. If desired, manually
install the wheel with its test dependencies and rerun the same tests:

```sh
python -m pip install --force-reinstall dist/mpds-*.whl 'pytest>=8' pillow pandas rich
python3 -m pytest --pyargs mpds mpds_generic
```

The Cython extensions target the Python 3.10 Limited API. cibuildwheel builds a
single `cp310-abi3` wheel per platform, compatible with CPython 3.10 and newer.
The repaired wheel must pass the stable-ABI audit and installed-package tests.

The bundle retains original library SONAMEs so compatible external GStreamer
plugins can resolve the same runtime. MPDS core discovers bundled plugins and
the matching scanner relative to its installed library. Hardware plugins can require
platform drivers and optional system libraries. Installed-wheel tests verify
single-runtime loading, bundled codec discovery, and the platform ABI.

The previously built x86-64 wheel passed these checks. The Pixi-driven release
workflow must also pass end to end before being considered validated.
