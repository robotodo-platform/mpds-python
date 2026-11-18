import gc

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat, TensorImage
from mpds.datatypes.tensor import Tensor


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
