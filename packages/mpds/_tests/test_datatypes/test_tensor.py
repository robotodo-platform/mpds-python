import gc

import numpy as np
import pytest

from mpds.datatypes.tensor import Tensor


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
    assert np.shares_memory(np.asarray(Tensor(original).to_cpu()), original)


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
    with pytest.raises(BufferError):
        tensor.__dlpack__(max_version=(0, 8))
    with pytest.raises(BufferError):
        tensor.__dlpack__(dl_device=(2, 0))
    with pytest.raises(ValueError):
        tensor.__dlpack__(stream=1)
    np.testing.assert_array_equal(np.from_dlpack(tensor), [0, 1, 2])
