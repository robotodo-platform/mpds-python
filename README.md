# mpds-python
Motion-Picture DataSet

The bindings use Cython in `packages/mpds/dataset/dataset.pyx`, with codec bindings
under `packages/mpds/codecs/`, and use `mpds-core` as the native engine.
The Python Dataset supports image tracks, JSON object columns (using Python's
`json`), and NumPy array columns (using `numpy.save`/`numpy.load`).
Custom Python codecs subclass `PythonDataEncoder` or `PythonDataDecoder`
and are registered through `DatasetCodecRegistry`. Shared codec records
(`DataConfig`, `Packet`, `EncodedDataSample`, `DataSample`) wrap native mpds-core
types through Cython instead of duplicating them as Python dataclasses.
Advanced CUDA DLPack stream interoperability remains a P1.5 enhancement; it
is not required for M1 parity.

## Test ownership

`mpds-core` owns native Dataset, MP4, codec, storage-compatibility, media-backend
and native Image/Tensor correctness tests. This repository tests only the
Python-specific boundary: Cython conversions and lifetimes, Python codecs,
CPU array/DLPack protocols, and Python Dataset adapter behavior. Advanced
CUDA/DLPack interoperability is outside M1. Do not add Python tests that
merely repeat native correctness tests through `Dataset`.

The V1/V2 golden datasets and expected-data manifest are owned by
`../mpds-core/tests/test_dataset/fixtures/`. Python tests use those exact files
directly; do not copy or regenerate them here. See the core
[`test ownership decision`](../mpds-core/docs/_internal/testing-boundary.md).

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
from mpds import Dataset, DatasetSpec, DatasetVersion, Fraction

spec = DatasetSpec({
    "version": "2.0.0",
    "index": {"type": "fraction"},
    "columns": {"annotations": {"type": "object"}},
})
assert spec.version == DatasetVersion(2, 0, 0)

dataset = Dataset.create("example.mp4", spec)
dataset.write(Fraction(0), {"annotations": {"label": "car"}})
dataset.close()

dataset = Dataset.open("example.mp4")
print(dataset.spec.to_dict())
print(dataset.read(Fraction(0)))
dataset.close()
```
