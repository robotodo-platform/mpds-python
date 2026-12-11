# Distribution and development: native build artifacts

The build, install, and test procedures are defined in the repository README.
The local `../mpds-core/dist` channel is temporary until Core is published.
Python consumes the `mpds-core` CMake target and must be rebuilt against the
matching Core packages after native API or ABI changes.

`pixi run dist` builds and tests the distribution artifacts; `pixi run pip install .`
installs the current workspace non-editably. CMake compiles the Cython modules
against the default Core SDK, and the wheel stages the portable runtime under
`mpds/_bindings/runtime/`. Native dependencies resolve through the installed
ELF library search paths, without a Python preload or separate runtime provider.

Generated native binaries are not source files. Old in-place extensions can
shadow Python modules when `packages/` is on `PYTHONPATH`. Check the installed
module origins when validating a wheel:

```sh
pixi run python -c "import mpds, mpds.dataset; print(mpds.__file__); print(mpds.dataset.__file__)"
```

Validate the freshly built wheel rather than an editable checkout or previous
artifact. Restart Python after replacing native libraries.
