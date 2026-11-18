# mpds-python
Motion-Picture DataSet

The Cython-backed `mpds.Dataset` inherits `BaseDataset` from
`packages/mpds_generic/dataset/base.py`, which extends the six-operation
`DatasetProtocol`. Native mpds-core owns the storage operations and
metadata-only count/range queries; the Python binding forwards coordinate
selections directly. `BaseDataset` supplies high-level views, column and
coordinate indexing, and interpolation. There is no separate `DatasetImpl`
or `DatasetView` class.
The generic module defines the `DatasetSpec` TypedDict for V2 schemas, also
exported from `mpds`. Schemas are ordinary dictionaries; versions are strings.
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

Use Pixi from this directory (configuration is in `pixi.toml`):

```sh
pixi run build
pixi run test
```

To install the bindings in editable mode together with the companion runtime:

```sh
python -m pip install -e . ../mpds-python-gst
```

The companion runtime stages its libraries during the pip build. Editable
bindings discover the companion's `mpds/lib` directory and load GStreamer
before loading the native extensions, without `GST_*` environment overrides.

The build compiles the native extension in an isolated Python build environment
and runs tests against the installed `mpds` package. Build files stay under
`build/`, not `packages/`.

Pixi maintains `pixi.lock` as part of the project for reproducible environments.

## Current API

```python
from fractions import Fraction
from mpds import Dataset, DatasetSpec, CreateOptions

spec = DatasetSpec({
    "version": "2.0.0",
    "index": {"type": "fraction"},
    "columns": {"annotations": {"type": "object"}},
})

dataset = Dataset.create("example.mp4", CreateOptions(spec))
dataset.append({"annotations": {"label": "car"}}, time=Fraction(0))
dataset.close()

dataset = Dataset.open("example.mp4")
print(dataset.spec)
print(dataset[Fraction(0)])
dataset.close()
```

The binding mirrors native option types: `CreateOptions`, `OpenOptions`,
`ColumnCreateOptions`, `ColumnOpenOptions`, `Device` and `DeviceType`.
Device types live in `mpds.device`.
For example, choose an encoder with
`CreateOptions(spec, column_options={"camera": ColumnCreateOptions(encoder="gstreamer:x264enc")})`.
Empty GStreamer selectors use GStreamer's factory ranks and compatible caps,
including frame dimensions and stream profiles. With no encoding format
specified, the ranked factory determines the format within MPDS's supported MP4
formats. Explicit factory selections remain authoritative.
`codec_registry=` supplies a plugin registry; its JSON/NumPy defaults remain
plugin policy. The former `spec=`, `codecs=`, `encoders=` and `decoders=` factory
shortcuts are replaced by these native options.

The protocol exposes `__mpdataset_read__`, `__mpdataset_write__` and the remaining
index and lifecycle hooks. Dataset exposes the public API inherited from
`BaseDataset`; point access is available through `dataset[coord]`.
The original `Coord`, `Key`, and `Value` type parameters are preserved throughout
Dataset, its protocol, selections, samples, and views. The MP4 adapter accepts
numeric time inputs (`int`, `float`, and `fractions.Fraction`) and returns exact
`Fraction` timestamps; C++ stores their native rational representation.
Range iteration returns shared
`DatasetSample` records with only `coord`, `key`, and `value`.
The iterator retains the private native owner shared by Dataset and its views.
Factories and views construct Dataset through its initializer.

The protocol methods `__mpdataset_read__`, `__mpdataset_count__` and
`__mpdataset_get_coord_range__` accept a `Selection` (or `None`).
`Selection` holds optional `coords` (an `Interval` with inclusive endpoints
or a sequence of exact coordinates) and `keys`. Counts and coordinate extents are
resolved from the native index without decoding samples. The
`__mpdataset_spec__` property returns a normalized V2 schema, including for
legacy V1 datasets. `spec` exposes this schema through `BaseDataset`.

Core owns logical Image/Tensor casting and schema validation. Python converts
Python array representations to native Tensor storage, retains plugin-owned
objects, and wraps results.

Registrations live with their codec modules: `register_codecs(registry)` in
`mpds.codecs.data_json` and `mpds.codecs.data_numpy`. Core's native codec modules
own their corresponding native registrations. `_bindings/python.hpp` contains the
CPython ownership and DLPack glue required by the bindings; `codecs/data_python`
contains the Python codec adapter.

Array-protocol inputs map to native Tensor values independently of the Dataset
schema. Core performs column lookup, logical casts and validation. Python codecs
receive the canonical bound value. Writer finalization requires explicit
`close()`, matching native Dataset; Python destruction only releases resources.


Image and Tensor presentation is available from `mpds.datatypes.image` and
`mpds.datatypes.tensor`. Repr shows
metadata only; Tensor repr does not read or print values. `tensor.show()` returns
a metadata-only viewer. Notebook representations retain the summary/details
wrapper; `mpds.options.mp_set_options(display_details=True)` expands it. `image.show()` displays the image in notebooks;
`image.to_pil()` converts it for Pillow. Image encoding uses the optional
`display` extra (`pip install 'mpds[display]'`). Tensor shape and dtype metadata
are provided by the native Tensor contract without materializing its data.
