# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisite: Pixi and the sibling `../mpds-core` checkout. The workspace
consumes local Conda packages from `../mpds-core/dist`: the development
environment uses the normal core build, while the SDK and runtime environments
used for wheel building use the portable build.

Build or refresh those packages:

```sh
cd ../mpds-core
pixi run build
cd ../mpds-python
```

Serve the local package directory as a temporary Conda channel while Pixi
resolves and installs the environments. The server is needed only on the host;
the manylinux container does not access the channel:

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory ../mpds-core/dist >/tmp/mpds-core-channel.log 2>&1 &
channel_pid=$!
trap 'kill "$channel_pid"' EXIT
pixi lock
pixi install --locked
pixi run --as-is pytest
```

The default environment installs the Python project in editable mode with its
test dependencies, the C++ compiler, and the normal `mpds-core-devel`
package. That package depends on its exact matching `mpds-core` runtime.
GStreamer dependencies are owned by mpds-core; Python does not depend directly
on mpds-gst or its SDK.

The `sdk` and `runtime` environments select the matching portable
`mpds-core-devel` and `mpds-core` packages. They share a solve group so both
select the same core build. The SDK provides headers and link libraries for
compiling the Cython extensions; the runtime prefix is bundled into the wheel.
The runtime environment includes OpenSSL for the bundled GStreamer plugins.
The local channel currently contains Linux x86-64 packages, so the lockfile is
temporarily limited to `linux-64`.

This local channel is temporary. Once mpds-core is published, replace
`http://127.0.0.1:8765` in `pixi.toml` with the published channel and
regenerate `pixi.lock`; the local HTTP server will no longer be needed.

Build the documentation with the `docs` dependency group:

```sh
pixi run --as-is python -m pip install --group docs
pixi run --as-is python -m sphinx -b html -n -W --keep-going docs docs/_build/html
pixi run --as-is python -m http.server --directory docs/_build/html 8000
```

## PyPI packaging

`pyproject.toml` owns Python package metadata and build-backend configuration.
`setup.py` implements the setuptools/Cython extensions and includes the
portable runtime in Linux wheels. Pixi owns the build environment, cibuildwheel
dependency, all cibuildwheel configuration and the `wheel` task; it does not
define or build a Conda package for mpds-python.

Linux wheels bundle the portable mpds-core runtime in `mpds/_runtime/`,
including GStreamer 1.28.9, codec plugins, the plugin scanner, native
dependencies and license notices. No separate GStreamer wheel is required.

With Docker installed and the local core channel served, build the sdist and
Linux wheel with one command:

```sh
pixi run wheel
```

The task builds from an sdist to avoid copying the entire development
workspace into the manylinux container. Pixi resolves the SDK and runtime
prefixes and passes them through cibuildwheel's `/host` mount as
`MPDS_SDK_PREFIX` and `MPDS_RUNTIME_PREFIX`. Setuptools uses the SDK for
compilation and copies the runtime into its build output, stripping debug
symbols from the copied libraries. No source-tree staging, Pixi executable,
lockfile mount, custom Docker volume or channel access is needed inside the
container. cibuildwheel builds the
`cp310-abi3` wheel, compatible with CPython 3.10 and newer, runs the configured
`auditwheel repair --exclude '*'`, and tests the **installed wheel** with
`python3 -m pytest --pyargs mpds mpds_generic`. The Linux test command
unsets `LD_LIBRARY_PATH` so the tests use the installed wheel's runtime.

The Cython extensions target the Python 3.10 Limited API. The bundle retains
original library SONAMEs so compatible external GStreamer plugins can resolve
the same runtime. MPDS core discovers bundled plugins and the matching
scanner relative to its installed library. Hardware plugins can require
platform drivers and optional system libraries.

The Pixi-driven x86-64 build passed end to end, including auditwheel repair and
installed-wheel tests. Native AArch64 release validation remains pending.
