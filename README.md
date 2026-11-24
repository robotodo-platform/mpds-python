# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisites: Pixi. Run commands from the repository root.

Set up and activate the native development environment in `.pixi/envs/default/`:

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

The default Pixi environment uses the standard Conda `mpds-core` build and its
conda-forge GStreamer dependencies. To develop against the portable core instead,
use `pixi shell -e portable` before installing the editable package.

## Packaging

Linux wheels contain the portable `mpds-core` runtime bundle directly inside
`mpds/_runtime/`. This includes GStreamer 1.28.9, its codec plugins, the
matching plugin scanner, native dependencies and license notices. No separate
GStreamer wheel is required.

Both `mpds-python` and `mpds-core` Conda packages have default and portable
build variants. The default uses conda-forge GStreamer; the portable core
produces a language-independent runtime archive from upstream Cerbero's runtime
tarball. The Python package selects the matching core variant and pins its
exact build for Conda runtime compatibility.

The Conda package reads Python runtime and build dependencies directly from
`pyproject.toml`. To build the default or portable Conda package into `dist/`:

```sh
pixi publish --path . --variant mpds_variant=default --target-dir dist
pixi publish --path . --variant mpds_variant=portable --build-string-prefix portable --target-dir dist
```

The `wheel` Pixi environment builds the native core and its dependencies,
including the private, pinned Cerbero build, before invoking `cibuildwheel`.
The wheel build simply extracts `share/mpds-core/portable-runtime.tar.gz` into
the Python package, compiles the Cython extensions, performs standard
`auditwheel repair`, and tests the installed package.

On Linux x86-64, with Docker installed and the sibling `mpds-core` checkout
available for the current Pixi source dependency, run:

```sh
pixi run -e wheel wheel
```

The task builds the source distribution and wheel under `dist/`. Pixi's
lockfile pins its native dependencies; `mpds-core` pins its Cerbero source
revision in `thirdparty/cerbero/recipe.yaml`. The existing local `mpds-core` source dependency must match the
committed revision used for the release. Native AArch64 release validation
remains pending.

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
