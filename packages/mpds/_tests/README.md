# Python binding tests

These tests cover behavior owned by the Python layer, not a second copy of
the native Dataset test suite.

- `test_dataset.py`: Python-to-native Dataset argument/value conversion,
  UTF-8 names, Image/Tensor wrapper ownership and forwarding of registered
  Python codec selectors. Keep storage/codec correctness in `mpds-core`.
- `test_codecs.py`: one encode/decode roundtrip per Python-owned codec
  protocol (JSON and NumPy). No Dataset, MP4, golden bytes, or codec-URI
  assertions.
- `test_image_tensor.py`: Python `__array__` / CPU DLPack behavior and Python
  allocation ownership.
- `test_legacy.py`: minimal Cython binding smoke coverage against the
  canonical V1/V2 fixtures owned by `mpds-core`.

The Python `MPDataset` adapter's selection, view, mixin and iteration contract
belongs here when that adapter is implemented. Reuse its generic protocol
tests rather than duplicating native Dataset tests.

For the full ownership rules, see
[`mpds-core`'s test ownership decision](../../../../mpds-core/docs/_internal/testing-boundary.md).
