# mpds-python

Motion-Picture DataSet Python implementation.

## Development

Prerequisite: [`pixi`](https://pixi.prefix.dev).

```sh
pixi run pip install .
```

## Testing

```sh
pixi run pip install ".[test]" pytest
pixi run python -m pytest
```

## Documentation

```sh
pixi run pip install ".[docs]" "jupyter-book>=1,<2"
pixi run jupyter-book build docs
```

## Packaging

```sh
pixi run dist
```

For manylinux 2.28 releases, build inside a manylinux 2.28 container:

```sh
pixi run -e system-toolchain dist
```
