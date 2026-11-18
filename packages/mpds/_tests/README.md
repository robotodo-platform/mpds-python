# Python binding tests

These tests cover behavior owned by the Python layer, not a second copy of
the native Dataset test suite.

- `test_dataset.py`: Python-to-native Dataset argument/value conversion,
  UTF-8 names, Image/Tensor wrapper ownership and forwarding of registered
  Python codec selectors. Keep storage/codec correctness in `mpds-core`.
- `test_boundary_lifetime.py`: invalid/uninitialized wrapper safety, required
  native arguments, exported storage lifetime, synchronous flush completion
  inside an active event loop and rejection of asynchronous Python flushes.
- `test_native_api.py`: conversion and forwarding of native runtime options,
  protocol arguments, sampled values and iterator lifetime.
- `test_dataset_protocol.py`: the generic dataset protocol boundary, including
  Python fractions, coordinate selection forwarding and V1 schema projection.
- `test_codecs.py`: one encode/decode roundtrip per Python-owned codec
  protocol (JSON and NumPy). No Dataset, MP4, golden bytes, or codec-URI
  assertions.
- `test_image_tensor.py`: Python `__array__` / CPU DLPack behavior and Python
  allocation ownership.
- `test_legacy.py`: minimal Cython binding smoke coverage against the
  canonical V1/V2 fixtures owned by `mpds-core`.

Higher-level views and interpolation belong in `mpds_generic` once implemented.
Keep native index correctness tests in `mpds-core` rather than repeating them
through the Python binding.

For the full ownership rules, see
[`mpds-core`'s test ownership decision](../../../../mpds-core/docs/_internal/testing-boundary.md).
