# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisite: Pixi and the sibling `../mpds-core` checkout. The workspace
consumes the default core SDK from `../mpds-core/dist` for development
and wheel building. The wheel stages the matching portable runtime in a
separate prefix.

Build or refresh those packages on each target architecture:

```sh
cd ../mpds-core
pixi run build
cd ../mpds-python
```

Pixi uses the local package directory as a Conda channel:

```sh
pixi lock
pixi install --locked
pixi run python -m pip install --editable '.[test]'
pixi run python -m pytest
```

The default Pixi environment provides Python, the native SDK and toolchain.
Linux-only wheel tools (`binutils`, `patchelf`, and `auditwheel`) and the
architecture-specific glibc 2.28 sysroot are declared under their Linux
targets in `pixi.toml`; they are not unconditional workspace dependencies.
The package declares its backend requirements and `test` extra in
`pyproject.toml`. Editable builds retain debug symbols and link against the
installed SDK. mpds-core supplies the GStreamer dependencies.

## Examples

`examples/orin_hello_world.py` is the Jetson Orin hardware-codec example. It
records and reads back two H.264 image columns and two ArrayCodec tensor
columns. The image schema intentionally leaves image dimensions and pixel
format unspecified. Run it on Orin with:

```sh
python examples/orin_hello_world.py
```

MPDS automatically discovers the Jetson BSP's `nvv4l2` and `nvvidconv`
GStreamer plugins when they are installed in the standard system plugin
directories; no `GST_PLUGIN_PATH_1_0` configuration or plugin symlinks are
required.

The lockfile resolves Linux x86-64 and AArch64 together. The local channel
must contain the core packages for both architectures to regenerate it.

This local channel is temporary. Once mpds-core is published, replace
`../mpds-core/dist` in `pixi.toml` with the published channel and
regenerate `pixi.lock`. Until then, the lockfile records local package paths
and must be regenerated if the checkout moves.

Build the documentation with the `docs` dependency group:

```sh
pixi run --as-is python -m pip install --group docs
pixi run --as-is python -m sphinx -b html -n -W --keep-going docs docs/_build/html
pixi run --as-is python -m http.server --directory docs/_build/html 8000
```

## PyPI packaging

`pyproject.toml` owns Python package metadata and build-backend configuration.
`scikit-build-core` invokes CMake to build the Cython extensions. The Pixi
`package` task installs the locked `runtime` environment under
`.pixi/envs/runtime/`. The build backend includes the prefix's `lib`,
`libexec`, and `share` trees in the wheel.

Linux wheels bundle the staged runtime in `mpds/_runtime/`,
including GStreamer 1.28.9, codec plugins, the plugin scanner, native
dependencies and license notices. No separate GStreamer wheel is required.

Build the sdist and Linux wheel with:

```sh
pixi run --locked package
```

Both Pixi platforms are constrained to glibc 2.28, matching mpds-core. Each
uses the corresponding Conda-forge compiler sysroot for the manylinux 2.28
baseline. Run the packaging task on the architecture you want to build for.
The task runs `python -m build` from the Pixi environment with a Release CMake
build. The build frontend installs `[build-system].requires` in its isolated
Python environment. The task then runs
`auditwheel repair --strip --exclude '*'` on the raw MPDS wheels for the
current architecture in `dist/`. The sdist and both forms of the wheel are
written there.

Check the repaired wheel with `auditwheel show` before publishing. The current
mpds-core bundle still has external shared library dependencies, including
OpenSSL and VA-API. Auditwheel reports `linux_x86_64` for the bundle even
though the repair step emits a `manylinux_2_28_x86_64` filename. Release
depends on resolving those runtime dependencies.

The Cython extensions target the Python 3.10 Limited API. The bundle retains
original library SONAMEs so compatible external GStreamer plugins can resolve
the same runtime. MPDS core discovers bundled plugins and the matching
scanner relative to its installed library. Hardware plugins can require
platform drivers and optional system libraries.
