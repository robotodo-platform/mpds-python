# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisite: Pixi and the sibling `../mpds-core` checkout. The workspace
consumes the default core SDK from `../mpds-core/dist` for development
and wheel building. The wheel stages the matching portable runtime in a
separate prefix.

Build or refresh those packages on each target architecture:

```sh
# TEMPORARY: This local core-build and workspace setup is only needed until
# mpds-core is published and this workspace can use its published packages.
cd ../mpds-core
pixi run build
cd ../mpds-python

pixi run install
```

The default Pixi environment provides Python, the native SDK and toolchain.
Linux-only wheel tools (`binutils`, `patchelf`, and `auditwheel`) and the
architecture-specific glibc 2.28 sysroot are declared under their Linux
targets in `pixi.toml`; they are not unconditional workspace dependencies.
The package declares its backend requirements and optional test dependencies
in `pyproject.toml`. `pixi run install` builds a Release wheel with the
portable runtime bundled and installs it non-editably into the default
environment. Repeat it after changing Python, Cython, or C++ sources.
mpds-core supplies the GStreamer dependencies.

## Testing

Testing is separate from workspace setup; it is not required to install or use
the development environment. The `test` extra contains test dependencies but
does not install the `pytest` runner:

```sh
pixi run python -m pip install pillow pandas rich pytest
pixi run python -m pytest
```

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
`build` and `install` tasks automatically prepare the default and `runtime`
environments. The build backend includes the runtime prefix's `lib`,
`libexec`, and `share` trees in the wheel.

Linux wheels bundle the staged runtime in `mpds/_bindings/runtime/`,
including GStreamer 1.28.9, codec plugins, the plugin scanner, native
dependencies and license notices. No separate GStreamer wheel is required.

Build the sdist and Linux wheel with:

```sh
pixi run build

# Use a different directory for the raw wheel and sdist.
pixi run build ./artifacts

# Build and install the current workspace into the default environment.
pixi run install
```

Both Pixi platforms are constrained to glibc 2.28, matching mpds-core. Each
uses the corresponding Conda-forge compiler sysroot. Run the build task on the
architecture you want to build for. `build` always rebuilds from the current
workspace. Its optional output argument (default `build/`) selects where the
raw wheel and sdist are written. It uses a build report to select only the
artifacts produced by that invocation, repairs the wheel with
`auditwheel repair --strip --exclude '*'`, and writes the repaired wheel and
sdist to `dist/`. Existing artifacts are not proactively deleted; artifacts
with matching filenames are overwritten.

`install` creates a unique temporary output directory under `build/`, invokes
`pixi run build` with that directory, and installs the original, unrepaired
wheel produced by that invocation. It removes only its own temporary
directory afterward. Thus installation always reflects the current workspace
without relying on stale build artifacts.

Check the repaired wheel with `auditwheel show` before publishing. The current
mpds-core bundle still has external shared library dependencies, including
OpenSSL and VA-API. The current C++ ABI requirements also prevent a genuine
manylinux 2.28 tag; the repaired wheel currently receives a
`manylinux_2_39` tag. Release compatibility still needs to be resolved.

The Cython extensions target the Python 3.10 Limited API. The bundle retains
original library SONAMEs so compatible external GStreamer plugins can resolve
the same runtime. MPDS core discovers bundled plugins and the matching
scanner relative to its installed library. Hardware plugins can require
platform drivers and optional system libraries.
