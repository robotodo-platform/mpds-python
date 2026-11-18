# mpds-python
Motion-Picture DataSet

The Cython-backed `mpds.Dataset` inherits `BaseDataset` from
`packages/mpds_generic/dataset/base.py`, which extends the six-operation
`DatasetProtocol`. Native mpds-core owns the storage operations and
metadata-only count/range queries; the Python binding forwards coordinate
selections directly. `BaseDataset` supplies high-level views, column and
coordinate indexing, and interpolation. There is no separate `DatasetImpl`
or `DatasetView` class.
The generic module also defines the V2 `DatasetSpecV2` TypedDict.
The legacy `todos/` sources remain archived references.
`mpds.codecs` owns codec records, the registry and Python codec implementations.
All three use `mpds-core` as the native engine.
The Python Dataset supports image tracks, JSON object columns (using Python's
`json`), and NumPy array columns (using `numpy.save`/`numpy.load`).
Custom Python codecs subclass `PythonDataEncoder` or `PythonDataDecoder`
and are registered through `DatasetCodecRegistry`. Shared codec records
(`DataConfig`, `Packet`, `EncodedDataSample`, `DataSample`) wrap native mpds-core
types through Cython instead of duplicating them as Python dataclasses.
Python data codec `flush()` methods are synchronous and must return `None`.
The adapter forwards them directly without importing `asyncio` or creating
event loops; native mpds-core codecs retain their C++ coroutine contracts.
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
from fractions import Fraction
from mpds import Dataset, DatasetSpec, DatasetVersion, CreateOptions

spec = DatasetSpec({
    "version": "2.0.0",
    "index": {"type": "fraction"},
    "columns": {"annotations": {"type": "object"}},
})
assert spec.version == DatasetVersion(2, 0, 0)

dataset = Dataset.create("example.mp4", CreateOptions(spec))
dataset.__mpdataset_write__(Fraction(0), {"annotations": {"label": "car"}})

dataset = Dataset.open("example.mp4")
print(dataset.spec.to_dict())
print(dataset[Fraction(0)])
dataset.close()
```

The binding mirrors native option types: `CreateOptions`, `OpenOptions`,
`ColumnCreateOptions`, `ColumnOpenOptions`, `Device` and `DeviceType`.
For example, choose an encoder with
`CreateOptions(spec, column_options={"camera": ColumnCreateOptions(encoder="gstreamer:x264enc")})`.
`codec_registry=` supplies a plugin registry; its JSON/NumPy defaults remain
plugin policy. The former `spec=`, `codecs=`, `encoders=` and `decoders=` factory
shortcuts are replaced by these native options.

The protocol exposes `__mpdataset_read__`, `__mpdataset_write__` and the remaining\nindex and lifecycle hooks; native `read`, `write` and `read_batch` are not\npublic Python methods. Point access is available through `dataset[coord]`.\nThe existing `read_range(...)` API is unchanged pending a separate review. All Python
timestamp values use the standard-library `fractions.Fraction`; C++ retains its
native exact rational representation. Range iteration returns native-backed
`DatasetSample` records with only `coord`, `column`, and `value`.
The iterator retains its Dataset.

The protocol methods `__mpdataset_read__`, `__mpdataset_count__` and
`__mpdataset_get_coord_range__` accept a `Selection` (or `None`).
`Selection` holds optional `coords` (an `Interval` with inclusive endpoints
or a sequence of exact coordinates) and `columns`. Counts and coordinate extents are
resolved from the native index without decoding samples. The
`__mpdataset_spec__` property returns a normalized V2 schema, including for
legacy V1 datasets; `spec` retains the native schema/version.

Core owns logical Image/Tensor casting and schema validation. Python converts
Python array representations to native Tensor storage, retains plugin-owned
objects, and wraps results.

Registrations live with their codec modules: `register_codecs(registry)` in
`mpds.codecs.data_json` and `mpds.codecs.data_numpy`. Core's native codec modules
own their corresponding native registrations. `python.hpp` contains only the
CPython ownership and DLPack glue required by the bindings; `codecs/data_python`
contains the Python codec adapter.

Array-protocol inputs map to native Tensor values independently of the Dataset
schema. Core performs column lookup, logical casts and validation. Python codecs
receive the canonical bound value. Writer finalization requires explicit
`close()`, matching native Dataset; Python destruction only releases resources.
