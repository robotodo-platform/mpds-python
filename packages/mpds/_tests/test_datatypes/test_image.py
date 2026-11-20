# SPDX-License-Identifier: Apache-2.0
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


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 3)])
def test_image_to_pil_preserves_pixels_and_lifetime(shape):
    pytest.importorskip("PIL.Image")
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = Image.cast(pixels)
    converted = image.to_pil()
    del image, pixels
    gc.collect()
    np.testing.assert_array_equal(
        np.asarray(converted),
        np.arange(np.prod(shape), dtype=np.uint8).reshape(shape),
    )


def test_image_cast_retains_tensor_storage():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tensor = Tensor(pixels)
    image = Image.cast(tensor)
    assert np.shares_memory(np.asarray(Image.cast(image)), pixels)
    del pixels, tensor
    gc.collect()
    np.testing.assert_array_equal(np.asarray(Tensor.cast(image)), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))
    np.testing.assert_array_equal(np.asarray(image.tensor()), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))


def test_image_and_tensor_casts():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tensor = Tensor.cast(pixels)
    assert isinstance(tensor, Tensor)
    assert np.shares_memory(np.asarray(Tensor.cast(tensor)), pixels)

    image = Image.cast(tensor)
    assert isinstance(image, Image)
    assert np.shares_memory(np.asarray(Image.cast(image)), pixels)
    assert image.format == ImageFormat.RGB24
    np.testing.assert_array_equal(np.asarray(image), pixels)
    np.testing.assert_array_equal(np.asarray(Tensor.cast(image)), pixels)

    gray = Image.cast(np.full((2, 2), 7, dtype=np.uint8))
    assert gray.format == ImageFormat.GRAY8
    with pytest.raises(ValueError, match="cannot infer image pixel format"):
        Image.cast(np.zeros(4, dtype=np.uint8))
    with pytest.raises(TypeError, match="DLPack"):
        Tensor.cast(object())


def test_image_format_enum_aliases_and_invalid_values():
    assert ImageFormat.L is ImageFormat.GRAY8
    assert ImageFormat.RGB is ImageFormat.RGB24
    with pytest.raises(ValueError):
        ImageFormat(999)
