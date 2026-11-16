# mpds-python
Motion-Picture DataSet

The bindings use Cython in `packages/mpds/dataset/dataset.pyx`, with codec bindings
under `packages/mpds/codecs/`, and use `mpds-core` as the native engine.
The Python Dataset supports image tracks, JSON object columns (using Python's
`json`), and NumPy array columns (using `numpy.save`/`numpy.load`).
Custom Python codecs subclass `PythonDataEncoder` or `PythonDataDecoder`
and are registered through `DatasetCodecRegistry`. Shared codec records
(`DataConfig`, `Packet`, `DataSample`, `DataFrame`) wrap native mpds-core
types through Cython instead of duplicating them as Python dataclasses.
CUDA DLPack stream interoperability remains to be integrated and validated.

## Development

Use Pixi from this directory (configuration is in `pyproject.toml`):

```sh
pixi run build
pixi run test
```

The build compiles the native extension in an isolated Python build environment
and runs tests against the installed `mpds` package. Build files stay under
`build/`, not `packages/`.

Pixi maintains `pixi.lock` as part of the project for reproducible environments.

## Current API

```python
from mpds import Dataset, DatasetSpec, Fraction

spec = DatasetSpec({
    "version": "2.0.0",
    "index": {"type": "fraction"},
    "columns": {"annotations": {"type": "object"}},
})

dataset = Dataset.create("example.mp4", spec)
dataset.write(Fraction(0), {"annotations": {"label": "car"}})
dataset.close()

dataset = Dataset.open("example.mp4")
print(dataset.read(Fraction(0)))
dataset.close()
```
