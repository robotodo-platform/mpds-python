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
    assert tensor.strides == (4, 1)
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
    assert result.strides == (10, 3, 1)
    assert not result.flags.writeable
    del tensor
    gc.collect()
    assert result[1, 1, 2] == 15


def test_tensor_cpu_view_is_zero_copy():
    original = np.arange(6, dtype=np.float64)
    assert np.shares_memory(np.asarray(Tensor(original).copy(device="cpu")), original)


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
    assert view.strides == array.strides
    del tensor, array
    gc.collect()
    np.testing.assert_array_equal(view, np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2])


def test_dlpack_producer_type_error_is_retried_once():
    class BrokenProducer:
        calls = 0

        def __dlpack_device__(self):
            return (1, 0)

        def __dlpack__(self, **kwargs):
            self.calls += 1
            raise TypeError("producer failed")

    producer = BrokenProducer()
    with pytest.raises(TypeError, match="producer failed"):
        Tensor(producer)
    assert producer.calls == 2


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


def test_native_capsule_retains_original_tensor_after_reinitialization():
    tensor = Tensor(np.arange(3, dtype=np.int32))
    capsule = tensor._native_capsule()
    tensor.__init__(np.arange(5, dtype=np.int32))
    del tensor
    gc.collect()
    np.testing.assert_array_equal(
        np.asarray(Tensor._from_native_capsule(capsule)), [0, 1, 2]
    )


@pytest.mark.parametrize("array", [np.arange(12, dtype=np.int16)[::-1],
                                   np.arange(12, dtype=np.int16).reshape(3, 4)[::-1, ::-1]])
def test_negative_strides(array):
    tensor = Tensor.from_dlpack(array)
    assert tensor.strides == tuple(s // array.itemsize for s in array.strides)
    assert np.shares_memory(np.asarray(tensor.copy()), array)
    np.testing.assert_array_equal(np.asarray(tensor), array)
    assert tensor.to_buffer() == array.tobytes()
    with pytest.raises(UnsupportedError, match="deep tensor copies"):
        tensor.copy(deep=True)


def test_from_buffer():
    data = bytes(range(6))
    tensor = Tensor.from_buffer(data, np.uint8, (6,), strides=(-1,), byte_offset=5)
    assert tensor.to_buffer() == data[::-1]
