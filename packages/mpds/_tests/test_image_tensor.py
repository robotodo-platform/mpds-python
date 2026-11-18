import gc

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat, TensorImage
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


def test_image_numpy_interop():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    image = TensorImage(pixels, ImageFormat.RGB24)
    assert isinstance(image, Image)
    assert (image.height, image.width) == (2, 2)
    assert image.format == ImageFormat.RGB24
    assert isinstance(image.tensor(), Tensor)
    assert np.shares_memory(np.asarray(image), pixels)
    assert np.shares_memory(np.asarray(image.tensor()), pixels)

    with pytest.raises(ValueError):
        TensorImage(pixels, ImageFormat.GRAY8)
    with pytest.raises(ValueError):
        TensorImage(pixels, ImageFormat.NV12)


def test_image_cast_retains_tensor_storage():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tensor = Tensor(pixels)
    image = Image.cast(tensor)
    assert Image.cast(image) is image
    del pixels, tensor
    gc.collect()
    np.testing.assert_array_equal(np.asarray(Tensor.cast(image)), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))
    np.testing.assert_array_equal(np.asarray(image.tensor()), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))


def test_tensor_cpu_view_is_zero_copy():
    original = np.arange(6, dtype=np.float64)
    assert np.shares_memory(np.asarray(Tensor(original).to_cpu()), original)
