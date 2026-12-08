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
    assert isinstance(image.to_tensor(), Tensor)
    assert np.shares_memory(np.asarray(image), pixels)
    assert np.shares_memory(np.asarray(image.to_tensor()), pixels)

    with pytest.raises(ValueError):
        TensorImage(pixels, ImageFormat.GRAY8)
    with pytest.raises(ValueError):
        TensorImage(pixels, ImageFormat.NV12)


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 3)])
def test_image_to_pil_preserves_pixels_and_lifetime(shape):
    pytest.importorskip("PIL.Image")
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = Image.from_tensor(pixels)
    converted = image.to_pil()
    del image, pixels
    gc.collect()
    np.testing.assert_array_equal(
        np.asarray(converted),
        np.arange(np.prod(shape), dtype=np.uint8).reshape(shape),
    )


def test_image_from_tensor_retains_storage():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tensor = Tensor(pixels)
    image = Image.from_tensor(tensor)
    assert np.shares_memory(np.asarray(image), pixels)
    del pixels, tensor
    gc.collect()
    np.testing.assert_array_equal(np.asarray(image), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))
    np.testing.assert_array_equal(np.asarray(image.to_tensor()), np.arange(12, dtype=np.uint8).reshape(2, 2, 3))


def test_image_tensor_conversions():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tensor = Tensor(pixels)
    assert isinstance(tensor, Tensor)
    assert np.shares_memory(np.asarray(Tensor(tensor)), pixels)

    image = Image.from_tensor(tensor)
    assert isinstance(image, Image)
    assert np.shares_memory(np.asarray(image), pixels)
    assert image.format == ImageFormat.RGB24
    np.testing.assert_array_equal(np.asarray(image), pixels)
    np.testing.assert_array_equal(np.asarray(image.to_tensor()), pixels)

    gray = Image.from_tensor(np.full((2, 2), 7, dtype=np.uint8))
    assert gray.format == ImageFormat.GRAY8
    with pytest.raises(ValueError, match="cannot infer image pixel format"):
        Image.from_tensor(np.zeros(4, dtype=np.uint8))
    with pytest.raises(TypeError, match="DLPack"):
        Tensor(object())


def test_image_format_enum_aliases_and_invalid_values():
    assert ImageFormat.L is ImageFormat.GRAY8
    assert ImageFormat.RGB is ImageFormat.RGB24
    with pytest.raises(ValueError):
        ImageFormat(999)


@pytest.mark.parametrize("format, size", [(ImageFormat.GRAY8, 4), (ImageFormat.RGB24, 12),
                                         (ImageFormat.YUV420P, 6), (ImageFormat.NV12, 6)])
def test_image_buffer_roundtrip(format, size):
    data = bytes(range(size))
    image = Image.from_buffer(data, 2, 2, format)
    assert image.format == format
    assert image.to_buffer() == data
