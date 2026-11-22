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

Prerequisite: the active Pixi environment from Development. Build a source distribution and a wheel for the active Python version and platform in `dist/`:

```sh
pip install build
python -m build
```

With the test dependencies installed and only the wheel to be tested in `dist/`, replace the editable installation with the wheel and run the tests:

```sh
pip install --force-reinstall dist/mpds-*.whl
python -m pytest
```

To build for another Python version, repeat in the corresponding Pixi environment (e.g. `pixi shell -e py310`).

Portable release wheels and Conda packages are not yet validated for distribution.
