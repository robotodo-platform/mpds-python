# Python binding tests

Test public API behavior, not implementation details. These tests cover
behavior owned by the Python layer, not a second copy of the native test suite.

- `test_dataset/`: Python argument/value conversion, option forwarding,
  protocol integration, Python stream I/O, exception translation and wrapper
  lifetime. Keep native selection, timestamp, storage and codec correctness
  in `mpds-core`.
- `test_datatypes/`: Python argument and return conversion, NumPy, PIL and
  DLPack interoperability, Python allocation ownership and representation.
  Keep native tensor layout, copy, device and image semantics in `mpds-core`.
- `test_codecs/`: Python-owned codec behavior, callback and exception
  handling across the native boundary, and Python sample conversion.

For passthrough APIs, cover the Python contract with representative inputs;
do not repeat native correctness matrices or assert internal storage layout
or call sequences. Higher-level view and interpolation semantics belong in
`mpds_generic`; keep native integration coverage focused on the boundary.
