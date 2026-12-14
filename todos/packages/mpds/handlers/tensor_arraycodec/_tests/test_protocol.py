# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy

from mpds.handlers.tensor_arraycodec.protocol import ArrayCodec


class TestArrayCodec:
    @pytest.mark.parametrize(
        "array",
        [
            numpy.array(1.5, dtype="<f4"),
            numpy.arange(12, dtype="<i4").reshape(3, 4),
            numpy.arange(12, dtype=">i4").reshape(3, 4),
            numpy.array([True, False], dtype="?"),
            numpy.array([b"abc", b"def"], dtype="S3"),
            numpy.array(["abc", "xyz"], dtype="U3"),
            numpy.array(["2026-01-01"], dtype="datetime64[ns]"),
            numpy.array([1, 2], dtype="timedelta64[ms]"),
            numpy.array([], dtype="<f8"),
            numpy.arange(20, dtype="<i8")[::2],
        ],
        ids=[
            "scalar",
            "little-endian",
            "big-endian",
            "bool",
            "bytes",
            "unicode-dtype",
            "datetime",
            "timedelta",
            "empty",
            "non-contiguous",
        ],
    )
    def test_roundtrip(self, array):
        result = ArrayCodec.loads(ArrayCodec.dumps(array))

        assert result.dtype == array.dtype
        assert result.shape == array.shape
        numpy.testing.assert_array_equal(result, array)

    @pytest.mark.parametrize(
        "array",
        [
            numpy.array([object()], dtype=object),
            numpy.array(
                [(1, 2.5), (3, 4.5)],
                dtype=[("index", "<i4"), ("value", "<f8")],
            ),
        ],
        ids=[
            "object",
            "structured",
        ],
    )
    def test_rejects_object_dtype(self, array):
        with pytest.raises(Exception):
            ArrayCodec.dumps(array)