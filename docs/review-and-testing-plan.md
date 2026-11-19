# Quick review and cleanup plan

- audit and propose fix for nonstandard, reinventing the wheel, and unmaintainable code/hacks - particularly the gstreamer impl in mpds-core.
- cleanup init to export user facing classes ONLY. SEE TODOS/PACKAGES/MPDS/__INIT__.PY!!!!
- formulate a concrete, ORGANIZED testing plan with clear boundaries btwn mpds-core and mpds-python. (SEE TESTS UNDER TODOS/PACKAGES/ FOR WHAT IT SHOULD LOOK LIKE)

## Scope and completed cleanup

The only behavior change in this review is the root namespace cleanup.
`mpds.__all__` now contains `Dataset`, `DatasetSpec`, `CreateOptions`,
`OpenOptions`, `ColumnCreateOptions`, and `ColumnOpenOptions`, following the
narrow root API in `todos/packages/mpds/__init__.py`.

Import images from `mpds.datatypes.image`, tensors from `mpds.datatypes.tensor`,
and devices from `mpds.device`,
codec extension contracts from `mpds.codecs`, and generic sample/selection types
from `mpds_generic.dataset.protocol`. These classes remain available; their
implementations and typing were not removed. Existing tests use these module
boundaries. Runtime initialization is unchanged in this small cleanup.

Everything below is a proposal, not a claim that the refactor is implemented.

## AV1 fix: scope and justification

MP4 AV1 packets contain temporal units. Core now declares that input alignment,
selects a compatible parser through GStreamer's registry, and reconstructs a
missing temporal delimiter using GStreamer's AV1 reader/writer APIs before
submission. Core also preserves sample durations stored in MP4.

This is standards-permitted packet reconstruction, not timestamp replacement:
AV1-in-MP4 §2.4 explicitly permits adding temporal delimiters when extracting
samples for decoding. No frame-rate field, invented timestamp, forced decoder,
or third-party patch was added. NVDEC decoded the original three cameras and
102 irregularly timed samples with exact PTS equality. This evidence covers the
reported case; it is not a conformance claim for every AV1 stream.

Sources: [AV1-in-MP4 §2.4](https://aomediacodec.github.io/av1-isobmff/#av1-sample-format)
and [GStreamer AV1 writer](https://gstreamer.freedesktop.org/documentation/codecparsers/gstav1bitwriter.html).

## GStreamer audit: proposed fixes, in order

Locations below are in `mpds-core/src/codecs/av_gstreamer/codec.cpp` unless stated.
Confirmed source behavior and review concerns are distinguished explicitly.

| Priority | Finding and evidence | Proposed change and acceptance check |
| --- | --- | --- |
| 1 | `select_device_plugin()` checks explicit CPU selections through the NVIDIA-specific classifier. A non-NVIDIA hardware factory can therefore pass that CPU check. Automatic selection already uses GStreamer's hardware classification. | Apply the same hardware classification to explicit and automatic CPU selection. Test the public device constraint, not a particular factory invocation. |
| 1 | `nvidia_backend()` guesses unavailable factories from names; `select_device_plugin()` synthesizes per-device factory names from a table. | Use registered factory metadata and actual supported device properties. Keep unavoidable backend-specific memory/context handling isolated. Do not guess replacement names; report unsupported selection precisely. Verify real device 0/nonzero-device behavior where hardware is available. |
| 1 | `Pipeline::start()`, `send_direct_events()`, and `submit()` use an `identity` source pad and manually emit stream/caps/segment events and push buffers. These are low-level GStreamer APIs, but MPDS now owns source behavior normally handled by a source element. | Evaluate the documented [appsrc](https://gstreamer.freedesktop.org/documentation/app/appsrc.html)/`appsink` path first. Replace this custom source transport if it meets lifecycle, latency, and memory requirements. Do not assume the current code is invalid solely because it is low-level, or build another source abstraction without measured need. |
| 1 | `check_bus()` discards GStreamer's debug text and originating element; several negotiation errors expose only a generic message. | Preserve the native error, element path, and relevant caps in one private error conversion helper. Verify useful diagnostics without treating the exact message text as the API. |
| 2 | The approximately 2,800-line file combines RFC 6381 handling, memory conversion, framing, pipeline assembly, device discovery, transport, and coroutine lifecycle. | Split those existing responsibilities into private implementation files. Keep the public codec API and typed native ownership unchanged; do not introduce a general graph framework. |
| 2 | Encoder timestamp remapping accepts a nearest match within two nanoseconds. The acceptable bound and ambiguous-match behavior are not explicit. This is a review concern, not a reproduced corruption claim. | Document or derive the conversion bound; test dense rational PTS, reorder, negative DTS, seeks, and collisions in core. Preserve exact sample associations; do not extend nearest-time guessing as an AV1 fix. |
| 2 | The encoder still has parser-name branches and fixed hardware pixel-format assumptions. Decoder parser selection already uses registry ranks/caps. | Use negotiated caps and registered capabilities where possible; retain explicit user selections. Separate storage-format facts from provider policy. Validate encoder output compatibility before removing existing constraints. |

Keep the existing standard pieces: GStreamer factory ranks/caps, native buffer
ownership, DLPack capsules required by DLPack, and rational-to-GstClockTime
conversion. Their presence alone is not evidence of a hack.

Outside core, `_gst._load_runtime` remains a global native preload and namespace
path scan. Review build/install search paths, including editable installs, before
removing it; moving the same preload into another module is not a substantive
fix. The companion runtime also stages every SDK plugin. Select required pipeline
capabilities rather than all plugins, then retain their real dependencies.
The current libav build directly needs X11, so deleting those libraries would
break it even after display plugins are excluded.

## Python/Cython and typing rules

Public typing is an acceptance requirement, not an optional later enhancement.
Keep one authoritative set of public signatures in implementation sources.
Do not add separately maintained `.pyi` files or `py.typed` markers. Audit
Python annotations on public constructors, properties and methods; Cython C
parameter declarations alone do not express the complete Python contract.

| Files | Keep this responsibility | Required cleanup |
| --- | --- | --- |
| `_core.pxd` | Private declarations matching actual C++ headers. | Audit signatures and ownership against core; no Python behavior or fabricated native APIs. |
| `datatypes/{image,tensor}.pxd`, `device.pxd`, `codecs/_native.pxd` | Shared Cython layouts and internal cross-module access. | Keep synchronized with implementations. Do not present them as Python typing or automatically promise a public Cython SDK. |
| `datatypes/{image,tensor}.py` (pure Cython mode), `device.pyx`, `codecs/_native.pyx` | Native ownership, ABI calls, and Python/native conversion. | Type all public constructors, properties, functions, return values, and nullable arguments. Keep those annotations in the implementation; do not duplicate signatures in stubs. Keep private fields/capsules private. |
| `dataset.py` | Existing pure-Python-mode Cython adapter and normal initializer path. | Retain this pattern; do not rename it to `.pyx` or add another facade merely for uniformity. Preserve its annotated public generic API without a parallel interface file. |
| `codecs/*.py`, `mpds_generic/**/*.py`, proposed viewers | Python behavior and presentation. | Annotate public signatures and containers in source; use standard NumPy typing. Do not create a second maintained typing interface. |

Preserve `Coord`, `Key`, and `Value` throughout public signatures, selections,
samples, views, and returns. Audit the actual native conversion limits separately:
private iteration currently returns Fraction/string values, and native storage
uses rational timestamps/string keys. A generic annotation alone does not prove
arbitrary runtime coordinate/key support. Do not hide a mismatch with `Any`,
blanket ignores, or narrower public TypeVars. Keep arbitrary Python payloads
explicitly typed as `object` where that is the real contract.

Check public source annotations and their runtime exposure, generic
selections/views/samples, nullable codec options, and array protocols. Compiled
Cython modules are not automatically understood by Python static checkers:
report that tooling limitation honestly rather than maintaining duplicate
interfaces, fabricating signatures or suppressing errors. New core APIs still
require the user's approval before implementation.

## Plan: restore Image/Tensor presentation

Reference: `todos/packages/mpds/data/image.py` and the existing
`mpds_generic.display`/dataset viewers. The TODO Image representation and HTML
viewer exist; no equivalent completed TensorViewer was found in the reference.

1. Add typed Python `ImageViewer` and `TensorViewer` objects under
   `mpds/viewers/`. Native Image/Tensor methods delegate to them lazily. Use
   composition: Cython extension classes cannot simply inherit the old pure
   Python mixin layout. Do not create competing Image/Tensor wrapper classes.
2. Restore cheap metadata-only `__repr__`, `show()`, and notebook representations.
   Image repr uses dimensions/format; Tensor repr uses shape/dtype/device.
   Tensor dtype metadata must come from the existing DLTensor description,
   never by converting a GPU tensor just to print it.
3. Reuse Pillow for PNG/JPEG. Tensor representations and the current Tensor
   viewer remain metadata-only, including their plain-text HTML body.
   Reuse the existing display wrapper rather than another HTML/widget framework.
   Keep optional display imports lazy. Repr must not encode images, iterate a
   Dataset, copy pixels, or transfer device memory. Materialization belongs to
   explicit display, with bounded previews and clear unsupported-format errors.
4. Cover RGB/gray, scalar/vector/matrix tensors, empty and noncontiguous tensors,
   missing optional dependencies, HTML escaping, and ownership after the original
   variable is released. Higher-rank tensors need explicit slicing or a summary;
   do not silently reinterpret every tensor as an image.

## Organized testing plan

Follow the directory structure and fixture-driven contract classes in
`todos/packages/mpds_generic/_tests/test_dataset/test_base/`, without carrying over
blanket `xfail`, placeholder assertions, or the deprecated `.metadata` name.
The existing `mpds-core/docs/_internal/testing-boundary.md` remains the ownership
rule: test behavior in the layer that implements it.

| Owner | Authoritative coverage | Exclusions |
| --- | --- | --- |
| `mpds-core/tests/test_container/` | MP4 sample bytes, PTS/DTS/duration, sample descriptions and indexes. | Python views, notebook display, or Python import layout. |
| `mpds-core/tests/test_codecs/` | Standalone encode/decode value and timing checks; parser/framing, EOS, cancellation, seeking/reorder and CPU/GPU memory contracts. | Opening Dataset to prove a codec protocol, private factory-call counts, or copied protocol wire-byte goldens. |
| `mpds-core/tests/test_dataset/` | Dataset/storage semantics, compatibility, exact CFR/VFR timelines, physical seeks, native concurrency. | Duplicating those assertions through Python. |
| `mpds_generic/_tests/` | Generic protocol/BaseDataset API, arbitrary coordinates/keys, selections, interpolation, lifecycle and manipulation. | Depending on MP4, GStreamer, or native device availability. |
| `mpds/_tests/` | Binding conversions, exceptions, Python ownership/GIL, NumPy/DLPack, Python codecs, public imports and viewers. | Exhaustive native media, timestamp, storage, or GPU correctness. |
| `mpds-python-gst/tools/` | Extracted-wheel plugin/library discovery, dependency closure, and decoding through stock GStreamer CLI tools. | ctypes test scaffolding, Dataset correctness, or silently using a different installed runtime as proof of a bundled one. |

Target Python layout:

```text
packages/mpds_generic/_tests/test_dataset/
  test_protocol.py
  test_base/conftest.py
  test_base/test_attributes.py
  test_base/test_lifecycle.py
  test_base/test_manipulation.py
  test_base/test_selection.py
  test_base/test_interpolation.py
packages/mpds/_tests/
  test_public_api.py
  test_typing/
  test_dataset/test_conversion.py
  test_dataset/test_protocol_adapter.py
  test_dataset/test_lifetime.py
  test_dataset/test_compatibility.py
  test_datatypes/test_image.py
  test_datatypes/test_tensor.py
  test_codecs/test_json.py
  test_codecs/test_numpy.py
  test_codecs/test_registry.py
  test_viewers/test_image.py
  test_viewers/test_tensor.py
```

The generic suite uses a small real in-memory protocol implementation and shared
fixtures, following the TODO tests. Run the small adapter subset against native
Dataset; do not use the protocol fixture to imitate MP4 or codec behavior.

First migrations:

1. Completed: AV1 VFR correctness now lives in core's
   `tests/test_dataset/test_dataset_video_timing.cpp`, with the fixture owned
   by core. Python retains V1/V2 binding compatibility checks in
   `test_dataset/test_compatibility.py`; it has no duplicate VFR oracle.
   Datatype and viewer checks now live under `test_datatypes/` and
   `test_viewers/`. Pytest uses namespace-aware importlib collection with the declared package
   source root, so these directories require no initializer files. Subclass setup is tested through retained
   state and usable views, without counting initializer invocations.
2. Split `test_dataset.py`, `test_native_api.py`, and `test_dataset_protocol.py`
   by the responsibilities above. Move cast/layout checks into datatype binding
   tests; keep codec option forwarding separate from codec correctness.
3. Split Python-owned JSON/NumPy protocol roundtrips by codec. Keep their existing
   observable encode→decode assertions; do not move them into native core.
4. Extend the generic TODO-style attributes/lifecycle/manipulation suite with
   current `.spec`, `DatasetSample.key`, and all three TypeVars. Remove structural
   assertions about private initializer calls where observable view/lifetime
   behavior provides the actual guarantee.

Execution lanes:

- Every change: generic Python contract tests, binding tests for affected modules,
  core unit tests when native code changes, and installed-package typing checks.
- Media integration: core CPU codec/container/Dataset cases with required plugins.
- NVIDIA: a separate real-GPU lane covering AV1/H.264/HEVC as supported, irregular
  exact timestamps, reorder, reset/flush, and retained image ownership. A skip is
  not a hardware pass; failures after capability detection remain failures.
- Distribution: build/extract/install wheel and sdist, regular and editable
  installs, companion present/absent, and supported platforms. Run GStreamer CLI
  checks in the extracted layout and verify dependency provenance.

Acceptance: one authoritative test/oracle per behavior, no private pipeline
layout assertions as correctness evidence, no fixed-FPS shortcut for VFR, and no
untyped public entry points or suppressed typing failures. Implement these
migrations in small changes; they are not part of this quick export cleanup.
