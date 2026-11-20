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
`mpds.codecs.common` defines codec records, the registry and Python codec base classes.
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

V1/V2 file compatibility and golden datasets are tested in `mpds-core`.
Python tests create their own temporary inputs and never depend on fixtures
or paths in a sibling repository.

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
bindings discover its `mpds.runtime.v1` entry point and activate `mpds_gst`
before loading the native extensions, without `GST_*` environment overrides.
The companion owns its libraries under `mpds_gst/lib`; it no longer extends
the `mpds` package.

The build compiles the native extension in an isolated Python build environment
and runs tests against the installed `mpds` package. Build files stay under
`build/`, not `packages/`.

Pixi maintains `pixi.lock` as part of the project for reproducible environments.

## Current API

```python
from fractions import Fraction
import numpy as np
from mpds import Dataset

spec = {
    "index": {"type": "fraction"},
    "columns": {
        "camera": {"type": "image", "shape": [64, 64, 3], "format": "rgb24"},
        "imu": {"type": "tensor", "shape": [3], "dtype": "float32"},
    },
}

with Dataset.create("example.mpds.mp4", spec, column_options={
    "camera": {"encoder": "gstreamer:x264enc", "time_base": Fraction(1, 30)},
    "imu": {"time_base": Fraction(1, 100)},
}) as dataset:
    dataset.append({"camera": np.zeros((64, 64, 3), dtype=np.uint8)}, time=Fraction(1, 30))
    dataset.append({"imu": np.array([0.1, 0.2, 0.3], dtype=np.float32)}, time=Fraction(1, 100))

with Dataset.open("example.mpds.mp4") as dataset:
    print(dataset.spec)
    print(dataset[Fraction(1, 30), "camera"])
    print(dataset[Fraction(1, 100), "imu"])
```

The schema version defaults to `2.0.0`. `time_base` is the timestamp unit in
seconds per column. The camera uses 1/30 second and the IMU uses 1/100 second;
the MP4 timescales are derived internally. Input timestamps must lie exactly
on the declared time-base grid; the default is `Fraction(1, 1_000_000)`.
Plain dictionaries are sufficient for schemas and per-column creation options.

The optional typed wrappers mirror native option types: `CreateOptions`, `OpenOptions`,
`ColumnCreateOptions`, `ColumnOpenOptions`, `Device` and `DeviceType`.
Device types live in `mpds.device`.
For example, choose an encoder with
`column_options={"camera": {"encoder": "gstreamer:x264enc"}}`.
Empty GStreamer selectors use GStreamer's factory ranks and compatible caps,
including frame dimensions and stream profiles. With no encoding format
specified, the ranked factory determines the format within MPDS's supported MP4
formats. Explicit factory selections remain authoritative.
`codec_registry=` supplies a plugin registry; its JSON/NumPy defaults remain
plugin policy. Existing `CreateOptions` instances are also accepted for native
option interop.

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
`mpds.codecs.data_json.codec` and `mpds.codecs.data_numpy.codec`. Core's native codec modules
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
wrapper. `image.show()` displays the image in notebooks;
`image.to_pil()` converts it for Pillow. Image encoding uses the optional
`display` extra (`pip install 'mpds[display]'`). Tensor shape and dtype metadata
are provided by the native Tensor contract without materializing its data.
