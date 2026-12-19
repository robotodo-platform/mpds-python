# SPDX-License-Identifier: Apache-2.0
import gc

import numpy as np
import pytest

from mpds.datatypes.image import Image, ImageFormat
from mpds.datatypes.tensor import Tensor
from mpds_generic.errors import UnsupportedError


def test_image_numpy_interop():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    image = Image(pixels, ImageFormat.RGB24)
    assert isinstance(image, Image)
    assert (image.height, image.width) == (2, 2)
    assert image.format == ImageFormat.RGB24
    assert isinstance(image.to_tensor(), Tensor)
    assert np.shares_memory(np.asarray(image), pixels)
    assert np.shares_memory(np.asarray(image.to_tensor()), pixels)

    with pytest.raises(ValueError):
        Image(pixels, ImageFormat.GRAY8)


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


def test_image_format_enum_aliases_and_invalid_values():
    assert ImageFormat.L is ImageFormat.GRAY8
    assert ImageFormat.RGB is ImageFormat.RGB24
    with pytest.raises(ValueError):
        ImageFormat(999)


def test_image_buffer_conversion():
    data = bytearray(range(12))
    image = Image.from_buffer(memoryview(data), 2, 2, ImageFormat.RGB24)
    result = image.to_buffer()
    assert isinstance(result, bytes)
    assert result == bytes(data)


def test_image_planes_numpy_interop_and_lifetime():
    y = np.arange(4, dtype=np.uint8).reshape(2, 2)
    uv = np.array([[[128, 129]]], dtype=np.uint8)
    image = Image((y, uv), format="nv12")
    planes = image.planes
    assert isinstance(planes, tuple)
    assert len(planes) == 2
    assert all(isinstance(plane, Tensor) for plane in planes)
    assert np.shares_memory(np.asarray(planes[0]), y)
    assert np.shares_memory(np.asarray(planes[1]), uv)

    del y, uv
    gc.collect()
    np.testing.assert_array_equal(np.asarray(planes[0]), np.arange(4, dtype=np.uint8).reshape(2, 2))
    np.testing.assert_array_equal(np.asarray(planes[1]), np.array([[[128, 129]]], dtype=np.uint8))


def test_image_constructor_dispatch_and_spec():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    from_array = Image(pixels, format="rgb24")
    assert from_array.format == ImageFormat.RGB24
    assert np.shares_memory(np.asarray(from_array), pixels)

    alias = Image(from_array, {"type": "image", "shape": [2, 2, 3], "format": "rgb24"})
    assert np.shares_memory(np.asarray(alias), pixels)

    raw = bytes(range(12))
    from_spec = Image(raw, {"type": "image", "shape": [2, 2, 3], "format": "rgb24"})
    assert from_spec.to_buffer() == raw
    from_kwds = Image(memoryview(bytearray(range(6))), shape=(2, 2), format="nv12")
    assert from_kwds.format == ImageFormat.NV12
    assert len(from_kwds.planes) == 2

    with pytest.raises(TypeError):
        Image(pixels, unknown_option=1)


def test_image_from_non_contiguous_numpy_view():
    bgr = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    rgb_view = bgr[:, :, ::-1]
    image = Image(rgb_view)
    assert image.format == ImageFormat.RGB24
    np.testing.assert_array_equal(np.asarray(image), rgb_view)


def test_image_reformat_binding_and_error_translation():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    image = Image(pixels, ImageFormat.RGB24)
    same = image.reformat("rgb24")
    assert isinstance(same, Image)
    assert same.format == ImageFormat.RGB24
    np.testing.assert_array_equal(np.asarray(same), pixels)

    with pytest.raises(UnsupportedError):
        image.reformat(ImageFormat.GRAY8)
