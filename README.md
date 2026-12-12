# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisites: Pixi and a sibling `mpds-core` checkout.

```sh
# Temporary, until mpds-core is published.
cd ../mpds-core
pixi run build
cd ../mpds-python

pixi run pip install .
```

## Testing

```sh
pixi run pip install ".[test]" pytest
pixi run python -m pytest
```

## Documentation

After completing the development setup, activate the Pixi environment:

```sh
pixi shell
pip install ".[docs]"
jupyter-book build docs
```

See [docs/README.md](docs/README.md) for details.

## Packaging

```sh
pixi run dist
```

For manylinux 2.28 releases, build Core and Python inside a manylinux 2.28 container:

```sh
# Temporary, until mpds-core is published.
cd ../mpds-core
pixi run build --variant toolchain=system
cd ../mpds-python

pixi run -e system-toolchain dist
```
