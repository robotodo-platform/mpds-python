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

## Packaging

Linux wheels bundle GStreamer 1.28.9, its codec plugins, the matching plugin
scanner, third-party license notices, and `libmpds_core.so` directly inside
`mpds`. No separate `mpds-gst` installation is needed.

Pixi resolves and builds the native dependencies through the existing
`mpds-core` Pixi package, including GPAC, jsoncons, and DLPack. The `wheel`
Pixi tasks check out and verify the pinned upstream Cerbero 1.28.9 commit,
then build the matching GStreamer codec SDK. `cibuildwheel` only bundles these native
artifacts, repairs the wheel, and tests the installed package; it does not
download or rebuild MPDS core or its dependencies.

On Linux x86-64, with Docker installed and the sibling `mpds-core` checkout
available for the current Pixi source dependency, run:

```sh
pixi run --locked --environment wheel wheel
```

The task builds the source distribution and wheel under `dist/`. Pixi's
lockfile pins its dependencies, while the `gst-source` task verifies the exact
Cerbero source commit. The final
GStreamer bundle is built by Cerbero from its upstream recipes and must pass
the codec-completeness check. The existing local `mpds-core` source
dependency must match the committed revision used for the release. Native
AArch64 release validation remains pending.

`cibuildwheel` runs standard `auditwheel repair`, strict ABI checks, and
`python3 -m pytest --pyargs mpds mpds_generic` against the **installed wheel**.
It fails if the bundled SDK lacks required codec plugins. If desired, manually
install the wheel with its test dependencies and rerun the same tests:

```sh
python -m pip install --force-reinstall dist/mpds-*.whl 'pytest>=8' pillow pandas rich
python3 -m pytest --pyargs mpds mpds_generic
```

The Cython extensions target the Python 3.10 Limited API. cibuildwheel builds a
single `cp310-abi3` wheel per platform, compatible with CPython 3.10 and newer.
The repaired wheel must pass the stable-ABI audit and installed-package tests.

The bundle retains original library SONAMEs, ensuring compatible external
GStreamer plugins can resolve the same runtime. The bundled plugin directory
has discovery precedence; standard Linux system plugin directories and any
existing user paths remain available. Hardware plugins can still require
platform drivers and optional system libraries. Installed-wheel tests verify
single-runtime loading, bundled codec discovery, and the platform ABI.

The previously built x86-64 wheel passed these checks. The Pixi-driven release
workflow must also pass end to end before being considered validated.
