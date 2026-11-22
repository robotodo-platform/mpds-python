# Release correctness audit

Audit date: 19 November 2026. This audits the existing suites, their ownership,
missing behaviors, and distribution checks. Passing the local suites is not a
release signoff: the open release gates below remain unresolved.

## Boundaries and evidence

| Owner | Behaviors reviewed | Authoritative tests |
| --- | --- | --- |
| Core spec | Schema validation, optional shape/dtype/format, user data, V1 JSON/ArrayCodec/NPY import | `tests/test_dataset/test_spec.cpp`, `test_dataset_schema.cpp` |
| Core container | Sample bytes, PTS/DTS/duration, sample descriptions, search, remux, independent/concurrent readers | `tests/test_container/` |
| Core Dataset | Create/open/close, sparse columns, range/batch/exact/previous reads, invalid rows, file compatibility, I/O, cancellation/concurrency | `tests/test_dataset/` |
| Core media | Standalone codec values, configuration/reset/flush, native image layouts, selection constraints, hardware paths | `tests/test_codecs/test_av_gstreamer/` |
| Core data codecs | JSON and ArrayCodec streams, metadata and values, reset, malformed payload recovery | `tests/test_codecs/test_data_json/`, `test_data_arraycodec/` |
| Core datatypes/utilities | Native tensor/image metadata, padded storage, ownership, DLPack, fractions, executor behavior | `tests/test_datatypes/`, `test_utils/` |
| Generic Python | Arbitrary comparable coordinates and keys, sparse rows, selections and composed views, previous/nearest interpolation, conversions, viewers | `packages/mpds_generic/_tests/` |
| Python binding | Argument/result conversion, exact Fraction values, Unicode, exceptions, reference ownership, NumPy/DLPack, Python codec callbacks/options | `packages/mpds/_tests/test_dataset/`, `test_datatypes/`, `test_codecs/` |
| Python presentation | Metadata summary, truncated NumPy content, image encoding/fallback, escaping, optional imports and display options | `packages/mpds/_tests/test_viewers/`, generic Dataset viewer test |
| Companion runtime | Extracted-wheel library/plugin discovery and AV1 decode with stock CLI tools | `mpds-python-gst/tools/test_wheel.py`, `tools/probe.py` |

Python tests generate their inputs locally and do not use core-owned V1/V2 fixtures.
Core owns file-format compatibility and the storage, media timing, and pixel-correctness oracle.
The duplicate companion plugin-discovery test was removed from Python;
the extracted-wheel CLI check is authoritative for that runtime.

## Changes from the audit

Tests now follow component directories instead of the previous flat Dataset,
codec, native API and lifetime files. The generic suite follows the TODO
attributes/manipulation layout using one in-memory implementation of the
protocol. It exercises BaseDataset behavior without imitating native storage.

Removed assertions about inheritance, internal aliases/helpers, module names,
TypeVar implementation attributes, cached object identity, private container
layout, I/O/cache counters, fixture existence/content setup, exact JSON
formatting, and exact native error wording. Public wildcard exports, returned
values, protocol metadata, errors, and zero-copy/lifetime guarantees remain
observable contracts and are still tested. The old rejection case for integer
indexes was removed because it contradicted the requested coordinate contract.

Focused tests exposed and fixed these behaviors:

- Empty selected datasets raised on `[:]`; they now produce an empty view.
- An empty index's unordered bounds reported a nonempty interval; it now
  reports an empty interval using ordinary comparisons.
- Previous and nearest interpolation could emit separate partial rows for the
  same coordinate across sparse columns. Finite requested results are now
  ordered by coordinate before row assembly. The existing streaming path for
  interval selections is retained.
- The text Dataset viewer failed on integer keys. It now formats generic keys
  as text, as the HTML viewer already did.
- A documented interval example compared an inexact float with a different
  exact Fraction. The example now uses exactly equal endpoints; no approximate
  comparison was added to Interval.

The requested API change is implemented: `.timeline` is renamed to `.index`,
without an alias, throughout Dataset, DatasetColumn and viewers. Native
`.index` is available after `Dataset.open()`, including views, and rejected on
created writers, including empty views. Writer index refresh is outside the
current contract; no mutation cache/invalidation framework was added.

Additional cases cover scalar/empty/padded/broadcast native tensors, Python
bool/unsigned/half/complex dtype conversion, malformed JSON/NPY/ArrayCodec
payloads, NumPy object-pickle rejection, codec streams across reset, Python
callback errors, context exit, missing requested values, sparse conversions,
and interpolation boundaries/order. These are representative behavior classes,
not exhaustive dtype × shape × backend products.

Distribution discovery now excludes source tests. A wheel built directly in an
old build directory included removed tests importing `DatasetSpecV2`. Release
validation uses the standard sdist-to-wheel build path, which starts the wheel
build from the sdist in a fresh directory.

## Executed checks

Host: Linux x86-64, Python 3.14, NVIDIA RTX 4060.

- Source Python suite: 132 tests passed, with Pillow, pandas and Rich installed.
- Core: 25 registered tests passed with the companion AV1 plugin available,
  including explicit CPU and CUDA AV1 VFR decoding and the two existing
  NVIDIA modes. No hardware pass is inferred from a skip.
- `pip install -e . ../mpds-python-gst` succeeded in the activated Pixi
  environment. Invoking its Python without activating the toolchain PATH
  fails companion source builds because Cargo is not discoverable.
- The companion extracted-wheel CLI probe decoded AV1 with bundled dav1d and
  verified plugin provenance: 466 runtime files.
- Standard sdist-to-wheel build and fresh-environment installation were checked.
  The source behavior suites also run against the installed wheel, outside the
  repository import path. Package contents exclude tests and contain no added
  `.pyi`, `py.typed`, datatype initializer, or former monolithic datatype module.
- Source typing was audited with mypy using `MYPYPATH=packages`, without error
  suppression. It does not pass; see the release gate below.

Python coverage was used to locate missing behaviors, not as a release
percentage target. Ordinary coverage does not measure the compiled Cython
bodies or native C++; those have their own behavior tests. Untested utility
branches alone are not a reason to add cases that merely reproduce code.

## v1a0 focused follow-up — 19 November 2026

Keep the milestone lanes separate. **Orin P0 is native `mpds-core` H.264
NVENC correctness**; **local P0 is `mpds-python` CPU decoding correctness
and v0 functionality/performance parity**. A Python wrapper test is not a
replacement for the core-owned hardware codec test.

- **Orin:** H.264 V4L2 B=0 CFR and nonzero-origin VFR Dataset MP4
  round-trips pass on Jetson Linux R36.5.0. Native codec timestamp
  reconstruction now discovers compatible GStreamer timestampers by caps,
  not H.264 or NVIDIA names. A 20-frame H.264 B=2 round-trip and a
  20-frame H.265 B=2 codec round-trip pass with the matching timestampers.
  An 18-frame H.264 B=2 stream still loses the last frame at upstream EOS,
  and VFR+B-frame DTS precision remains unresolved. These are **not**
  part of the validated B=0 v1a0 path. See the
  [core Orin R36.5 report](../../mpds-core/docs/_internal/reports/jetson-orin-r36-timestamp-eos-2026-11-19.md).
- **AV1 (additional check):** Orin native MPDS encoding retained all 18
  exact nonzero-origin VFR PTS; FFmpeg independently decoded all 18
  frames with the expected ordered pixel markers. Local core AV1
  Dataset VFR timing passes with the optional bundled `dav1ddec`
  plugin. No AV1 timestamper was used or required in these tests.
- **Local Python decoding:** The current bindings and rebuilt core
  passed V1/V2 H.264 compatibility fixtures (24 frames and 11 data
  samples each), including exact timestamps, frame identity, reversed
  access and reopened sessions, plus six AV1 VFR samples.
- **Full source test lane:** The latest run passed **134 tests**;
  one pandas-dependent test could not import pandas because
  `python-dateutil` is missing from the active test environment.
  An independent rerun with the existing `python-dateutil` package
  temporarily available from the core SDK passed **135/135 tests**.
  The Python test environment itself still needs to declare/provision
  its missing dependency before a self-contained green lane is claimed.
- **CPU parity:** The measured v0 baseline is PyPI `mpds==0.3.1a1`.
  The previous matched CPU run recorded 205.757 ms versus 208.869 ms
  for fully materialized episode reads, but 5.558 versus 4.724 ms for
  fresh materialized point reads and 3.978 versus 3.324 ms for
  one-frame CPU encoding (candidate versus v0). Thus **all CPU
  performance parity is not yet established**; the optional comparison
  during this hardware/AV1 investigation is not a new benchmark.
- **CPU decoding optimization, subsequent Release retest:** Restored
  pre-conversion preroll filtering and parallel independent video-column
  reads in `mpds-core`. On the same three-camera episode, fully
  materialized fresh AV1 point reads now take **2.62 ms** versus
  **4.54 ms** for v0 and **5.33 ms** for the prior candidate. The
  equivalent H.264 episode takes **2.60 ms** versus **10.81 ms**
  for v0. Full-episode AV1 is **193.2 ms** versus **204.6 ms** for v0;
  H.264 is **207.4 ms** versus **265.2 ms**. All comparisons used
  controlled one-thread-per-decoder settings. The new three-camera
  reads use approximately **2.2 CPU cores**; this is not a global
  decoder CPU limit. Python tests passed **135/135**, and **72/72**
  selected RGB images matched the preceding native build byte-for-byte.
  One existing native-image encoder timing test still fails with the
  unchanged old and new native libraries in the tested environment;
  do not count it as passing. CPU decode performance parity for this
  episode is now achieved, but CPU encoding and release packaging
  gates remain separate.
- **Implementation correction, uncommitted:** The 2.62/2.60 ms point
  times above came from per-read `std::async` workers, since rejected.
  Generic `utils::when_all()` now starts *all* selected column
  coroutines without introducing threads. The backend's direct
  GStreamer decoder runs `gst_pad_push()` synchronously, so the revised
  Release measurements are **5.17 ms AV1** and **5.34 ms H.264** per
  three-camera point read, at about one core. Full-episode results
  remain **197.8 ms AV1** and **206.3 ms H.264**. These supersede the
  claimed threaded speedup; AV1 fresh point-read latency versus v0
  remains open as a backend performance concern, not a reason to
  add scheduling logic to Dataset.

The broader release gates below remain separate from these focused
runtime results. In particular, unresolved source typing, index
generality, wheel/platform CI and dependency provenance must be
completed or explicitly scoped out of the v1a0 support claim before
publishing. AV1 encode and NVIDIA B-frame enhancements do not expand
the P0 milestone automatically.

## Open release gates

| Priority / owner | Finding | Required acceptance |
| --- | --- | --- |
| Blocker: core, then binding | Native storage still uses `Timestamp = Fraction`, string-keyed `Row`, and a spec validator requiring Fraction indexes. Python generics do not restore arbitrary native coordinate/key support. `CreateOptions` rejects a string index. | Restore the previously requested native coordinate/key behavior in core, then test the binding with representative non-Fraction coordinates and non-string keys. Do not narrow TypeVars or add tests that bless the restriction. |
| Blocker: Python typing | `_native.pyx` and `device.pyx` still lack Python-facing annotations on many constructors/properties/methods; BaseDataset is incompletely annotated. The source typing probe also finds comparison bounds, overload/alias issues and missing dependency typing. Compiled-module discovery remains a separate tooling limitation. | Finish source annotations and resolve the checker findings using the single implementation sources. No duplicate stubs, marker files, blanket ignores or claims that runtime generic tests prove static typing. |
| Blocker: CI/distribution | `.github/workflows/test.yml` installs the package without provisioning mpds-core. Its macOS/Windows and Python 3.10 lanes were not reproduced locally. | Provision the native SDK using the standard build environment; execute each advertised platform/Python lane against built artifacts. Do not skip missing prerequisites to obtain a green job. |
| Gate: distribution | Local source installs require the SDK and Cargo; this does not prove that released wheels work without the build environment. The companion wheel remains large and includes transitive display libraries. | Verify dependency provenance/closure and regular/editable installs per supported platform, with and without the optional runtime. Build/stage capability dependencies rather than deleting libraries from an existing dependency chain. |
| Gate: core media | Explicit CPU factory checks still use NVIDIA classification; nonzero devices and non-NVIDIA hardware remain unverified. Native error conversion still discards GStreamer source/debug details. The custom source-event transport remains substantial maintenance surface. | Use actual registry/device capabilities for selection, preserve native diagnostic context, and test observable device constraints where that hardware exists. Evaluate a standard appsrc replacement separately; do not undertake a large media refactor solely to raise test coverage before release. |

Negative-stride tensor import, advanced CUDA/DLPack handoff, WebCodecs/browser
execution, Jetson, and sanitizer runs are not claimed by this host run. The
existing boundary document treats advanced CUDA/DLPack as an enhancement,
not automatic M1 parity. Confirm any broader advertised support before release.

## Repeatable gates

From mpds-python in its activated build environment:

```sh
python -m pip install -e '.[test]' ../mpds-python-gst
python -m pytest -q
python -m build --no-isolation
python ../mpds-python-gst/tools/test_wheel.py
```

Core uses its own configured SDK environment:

```sh
cmake -S tests -B build/tests -DMPDS_TEST_NVIDIA=ON
cmake --build build/tests -j 4
ctest --test-dir build/tests --output-on-failure --timeout 60
```

Enable NVIDIA only in a real NVIDIA lane. Supply an available AV1 CPU plugin
through GStreamer's standard plugin search configuration; the companion
manifest identifies its plugin directory. A required lane with skipped tests
has not passed. CPU/CUDA timing tests share one core-owned fixture and oracle.

There is no new test framework, duplicated serialization oracle, native API,
third-party patch, factory-call expectation, or branch-percentage gate.
