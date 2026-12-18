# SPDX-License-Identifier: Apache-2.0
import gc

import numpy as np
import pytest

from mpds.datatypes.tensor import Tensor
from mpds_generic.errors import UnsupportedError


def test_tensor_numpy_interop():
    original = np.arange(12, dtype=np.int16).reshape(3, 4)
    tensor = Tensor(original)
    assert tensor.shape == (3, 4)
    assert tensor.__dlpack_device__() == (1, 0)

    view = np.asarray(tensor)
    assert np.array_equal(view, original)
    assert np.shares_memory(view, original)
    assert not view.flags.writeable
    assert np.shares_memory(np.asarray(tensor, copy=False), original)
    assert not np.shares_memory(np.asarray(tensor, copy=True), original)
    assert np.asarray(tensor, dtype=np.float32).dtype == np.float32
    with pytest.raises(ValueError):
        np.asarray(tensor, dtype=np.float32, copy=False)


def test_tensor_dlpack_and_strided_owner():
    storage = np.arange(20, dtype=np.uint8)
    original = np.ndarray((2, 2, 3), dtype=np.uint8, buffer=storage,
                          strides=(10, 3, 1))
    tensor = Tensor(original)
    del original, storage
    gc.collect()

    result = np.from_dlpack(tensor)
    assert not result.flags.writeable
    del tensor
    gc.collect()
    np.testing.assert_array_equal(result, [[[0, 1, 2], [3, 4, 5]],
                                          [[10, 11, 12], [13, 14, 15]]])


def test_tensor_copy_accepts_device_string():
    original = np.arange(6, dtype=np.float64)
    tensor = Tensor(original)
    result = tensor.copy(device="cpu")
    assert isinstance(result, Tensor)
    np.testing.assert_array_equal(np.asarray(result), original)
    with pytest.raises(UnsupportedError):
        tensor.copy(deep=True)


@pytest.mark.parametrize('array', [np.asarray(7, dtype=np.int32), np.empty((0, 3), dtype=np.float64), np.arange(12, dtype=np.int16).reshape(3, 4)[:, ::2]])
def test_tensor_metadata(array):
    tensor = Tensor(array)
    assert tensor.shape == array.shape
    assert tensor.dtype == array.dtype
    text = repr(tensor)
    dimensions = 'x'.join(str(size) for size in array.shape) or '()'
    assert text == f'<Tensor {dimensions} {array.dtype.name}>'


def test_tensor_reinitialization_retains_exported_storage():
    original = np.arange(4, dtype=np.int16)
    replacement = np.arange(6, dtype=np.int16)
    tensor = Tensor(original)
    exported = np.asarray(tensor)
    tensor.__init__(replacement)
    np.testing.assert_array_equal(exported, original)
    assert np.shares_memory(np.asarray(tensor), replacement)
    with pytest.raises(TypeError):
        tensor.__init__(object())
    assert np.shares_memory(np.asarray(tensor), replacement)
    del tensor, original, replacement
    gc.collect()
    np.testing.assert_array_equal(exported, np.arange(4, dtype=np.int16))


@pytest.mark.parametrize('dtype', [np.bool_, np.uint64, np.float16, np.complex128])
def test_tensor_dtype_and_values_follow_numpy(dtype):
    values = np.asarray([0, 1, 2], dtype=dtype)
    tensor = Tensor(values)
    assert tensor.dtype == values.dtype
    assert tensor.shape == values.shape
    np.testing.assert_array_equal(np.asarray(tensor), values)


def test_dlpack_rejects_unsupported_copy_and_transfer():
    tensor = Tensor(np.arange(3, dtype=np.int32))
    with pytest.raises(BufferError):
        tensor.__dlpack__(copy=True)
    assert tensor.__dlpack__(max_version=(0, 8)) is not None
    with pytest.raises(BufferError):
        tensor.__dlpack__(dl_device=(2, 0))
    with pytest.raises(ValueError):
        tensor.__dlpack__(stream=1)
    np.testing.assert_array_equal(np.from_dlpack(tensor), [0, 1, 2])


def test_legacy_dlpack_producer_retains_strided_storage():
    class LegacyProducer:
        def __init__(self, array):
            self.array = array

        def __dlpack_device__(self):
            return self.array.__dlpack_device__()

        def __dlpack__(self, stream=None):
            return self.array.__dlpack__(stream=stream)

    array = np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2]
    tensor = Tensor(LegacyProducer(array))
    view = np.asarray(tensor)
    assert np.shares_memory(view, array)
    del tensor, array
    gc.collect()
    np.testing.assert_array_equal(view, np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2])


def test_dlpack_producer_type_error_propagates():
    class BrokenProducer:
        def __dlpack_device__(self):
            return (1, 0)

        def __dlpack__(self, **kwargs):
            raise TypeError("producer failed")

    producer = BrokenProducer()
    with pytest.raises(TypeError, match="producer failed"):
        Tensor(producer)


def test_legacy_dlpack_consumer_retains_owner():
    class LegacyExport:
        def __init__(self, tensor):
            self.tensor = tensor

        def __dlpack__(self):
            return self.tensor.__dlpack__()

        def __dlpack_device__(self):
            return self.tensor.__dlpack_device__()

    tensor = Tensor(np.arange(10, dtype=np.float32))
    view = np.from_dlpack(LegacyExport(tensor))
    assert np.shares_memory(view, np.asarray(tensor))
    del tensor
    gc.collect()
    np.testing.assert_array_equal(view, np.arange(10, dtype=np.float32))


def test_tensor_wrapper_retains_original_after_reinitialization():
    tensor = Tensor(np.arange(3, dtype=np.int32))
    retained = Tensor(tensor)
    tensor.__init__(np.arange(5, dtype=np.int32))
    del tensor
    gc.collect()
    np.testing.assert_array_equal(np.asarray(retained), [0, 1, 2])


@pytest.mark.parametrize("array", [np.arange(12, dtype=np.int16)[::-1],
                                   np.arange(12, dtype=np.int16).reshape(3, 4)[::-1, ::-1]])
def test_negative_strides(array):
    tensor = Tensor.from_dlpack(array)
    result = np.asarray(tensor)
    assert np.shares_memory(result, array)
    np.testing.assert_array_equal(result, array)


def test_from_buffer_converts_python_arguments():
    data = np.arange(6, dtype=np.int16)
    tensor = Tensor.from_buffer(memoryview(data), np.int16, (2,), strides=(2,), byte_offset=2)
    np.testing.assert_array_equal(np.asarray(tensor), [1, 3])
    result = tensor.to_buffer()
    assert isinstance(result, bytes)
    assert result == data[1:5:2].tobytes()


@pytest.mark.parametrize(
    "array",
    [
        np.array(["hello", "café"], dtype=str),
        np.array(["abc", "xyz"], dtype=">U3"),
        np.array([b"abc", b"def"], dtype="S3"),
        np.array([b"", b""], dtype="S0"),
        np.array(["2026-01-01", "2026-12-18"], dtype="datetime64[ns]"),
        np.array([1, 2], dtype="timedelta64[ms]"),
        np.array(["a", "bb", "ccc", "dddd"], dtype=str)[::-2],
    ],
)
def test_tensor_non_dlpack_dtypes_roundtrip(array):
    tensor = Tensor(array)
    assert tensor.shape == array.shape
    assert tensor.dtype == array.dtype
    result = np.asarray(tensor)
    assert not result.flags.writeable
    assert result.dtype == array.dtype
    np.testing.assert_array_equal(result, array)
    with pytest.raises(UnsupportedError):
        tensor.__dlpack__()


def test_tensor_from_buffer_string_dtype():
    array = np.array(["foo", "bar"], dtype=str)
    tensor = Tensor.from_buffer(array.tobytes(), array.dtype, array.shape)
    assert tensor.dtype == array.dtype
    assert tensor.shape == array.shape
    np.testing.assert_array_equal(np.asarray(tensor), array)
