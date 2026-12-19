# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

import enum

import cython
import cython.cimports.mpds._bindings.datatypes.image as core_image
import numpy
import numpy.typing

from cython.cimports.cpython.pycapsule import (
    PyCapsule_GetPointer,
)
from cython.cimports.libcpp.memory import shared_ptr
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.vector import vector
from cython.cimports.libc.stdint import uint8_t
from cython.cimports.cpython.bytes import PyBytes_FromStringAndSize
import cython.cimports.mpds._bindings.datatypes.tensor as core_tensor
from mpds.datatypes.tensor import Tensor

from mpds._utils.imports import check_imports
from mpds.viewers.image import ImageViewer
from mpds_generic.display import ViewableMixin

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


class ImageFormat(enum.IntEnum):
    GRAY8 = cython.cast(cython.int, core_image.ImageFormat_GRAY8)
    RGB24 = cython.cast(cython.int, core_image.ImageFormat_RGB24)
    YUV420P = cython.cast(cython.int, core_image.ImageFormat_YUV420P)
    NV12 = cython.cast(cython.int, core_image.ImageFormat_NV12)
    L = GRAY8
    RGB = RGB24


_FORMAT_NAMES: dict[str, ImageFormat] = {
    "gray": ImageFormat.GRAY8,
    "gray8": ImageFormat.GRAY8,
    "l": ImageFormat.GRAY8,
    "rgb": ImageFormat.RGB24,
    "rgb24": ImageFormat.RGB24,
    "yuv420p": ImageFormat.YUV420P,
    "nv12": ImageFormat.NV12,
}


def _parse_format(value) -> ImageFormat:
    if isinstance(value, ImageFormat):
        return value
    if isinstance(value, str):
        key = value.lower()
        if key in _FORMAT_NAMES:
            return _FORMAT_NAMES[key]
        raise ValueError(f"unknown ImageFormat: {value!r}")
    return ImageFormat(value)


def _parse_spec(spec, spec_kwds: dict[str, Any]) -> tuple[ImageFormat | None, tuple[int, ...] | None]:
    fmt = None
    shape = None
    if spec is not None:
        if isinstance(spec, Mapping):
            for key, val in spec.items():
                if key == "type":
                    if val != "image":
                        raise ValueError(f"expected image spec type, got {val!r}")
                elif key == "format":
                    fmt = None if val is None else _parse_format(val)
                elif key == "shape":
                    shape = None if val is None else tuple(int(d) for d in val)
                else:
                    raise TypeError(f"unexpected Image spec key: {key!r}")
        elif isinstance(spec, (ImageFormat, str, int)):
            fmt = _parse_format(spec)
        else:
            raise TypeError(f"Image spec must be a mapping or ImageFormat, got {type(spec).__name__}")

    for key, val in spec_kwds.items():
        if key == "format":
            fmt = None if val is None else _parse_format(val)
        elif key == "shape":
            shape = None if val is None else tuple(int(d) for d in val)
        else:
            raise TypeError(f"unexpected Image keyword argument: {key!r}")

    return fmt, shape


def _validate_shape(image: "Image", shape: tuple[int, ...]) -> None:
    if len(shape) == 3:
        if image.format != ImageFormat.RGB24 or shape != (image.height, image.width, 3):
            raise ValueError(
                f"image shape {(image.height, image.width)} ({image.format.name}) "
                f"does not match expected shape {shape}"
            )
    elif len(shape) == 2:
        if shape != (image.height, image.width):
            raise ValueError(
                f"image shape {(image.height, image.width)} does not match expected shape {shape}"
            )
    else:
        raise ValueError(f"invalid image shape: {shape}")


@cython.cclass
class Image:
    _value: shared_ptr[core_image.ConstImage]

    def _native_capsule(self):
        self._require_initialized()
        return core_image.image_capsule(self._value)

    def __cinit__(self):
        self._value = shared_ptr[core_image.ConstImage]()

    def __init__(self, content, spec=None, **spec_kwds) -> None:
        fmt, shape = _parse_spec(spec, spec_kwds)
        built: Image
        if isinstance(content, Image):
            built = content
            built._require_initialized()
            self._value = built._value
            if fmt is not None and self.format != fmt:
                raise ValueError(
                    f"image format {self.format.name} does not match expected {fmt.name}"
                )
            if shape is not None:
                _validate_shape(self, shape)
            return

        if isinstance(content, (bytes, bytearray, memoryview)):
            if fmt is None or shape is None:
                raise ValueError("constructing Image from raw bytes requires both shape and format")
            if len(shape) == 3:
                if fmt != ImageFormat.RGB24 or shape[2] != 3:
                    raise ValueError(f"invalid shape {shape} for format {fmt.name}")
                height, width = shape[0], shape[1]
            elif len(shape) == 2:
                if fmt == ImageFormat.RGB24:
                    raise ValueError(f"invalid shape {shape} for format {fmt.name}")
                height, width = shape[0], shape[1]
            else:
                raise ValueError(f"invalid image shape: {shape}")
            built = Image.from_buffer(content, width, height, fmt)
            self._value = built._value
            return

        if isinstance(content, (tuple, list)):
            built = Image.from_planes(content, fmt)
            self._value = built._value
            if shape is not None:
                _validate_shape(self, shape)
            return

        built = Image.from_tensor(content, fmt)
        self._value = built._value
        if shape is not None:
            _validate_shape(self, shape)

    @cython.cfunc
    def _require_initialized(self) -> cython.void:
        if self._value.get() == cython.NULL:
            raise RuntimeError("Image is not initialized")

    @staticmethod
    def from_tensor(source, format=None) -> "Image":
        native_tensor: shared_ptr[core_tensor.ConstTensor] = (
            core_tensor.tensor_from_capsule(Tensor(source)._native_capsule())
        )
        selected: optional[core_image.ImageFormat] = optional[core_image.ImageFormat]()
        if format is not None:
            selected = cython.cast(
                core_image.ImageFormat, cython.cast(cython.int, _parse_format(format))
            )
        return Image._from_cpp(core_image.Image.from_tensor(native_tensor, selected))

    @staticmethod
    def from_planes(planes, format=None) -> "Image":
        native_planes: vector[shared_ptr[core_tensor.ConstTensor]] = (
            vector[shared_ptr[core_tensor.ConstTensor]]()
        )
        for plane in planes:
            native_planes.push_back(
                core_tensor.tensor_from_capsule(Tensor(plane)._native_capsule())
            )
        selected: optional[core_image.ImageFormat] = optional[core_image.ImageFormat]()
        if format is not None:
            selected = cython.cast(
                core_image.ImageFormat, cython.cast(cython.int, _parse_format(format))
            )
        return Image._from_cpp(core_image.Image.from_planes(native_planes, selected))

    @staticmethod
    def from_buffer(buffer, width: int, height: int, format) -> "Image":
        data: vector[uint8_t] = bytes(buffer)
        selected: cython.int = int(_parse_format(format))
        return Image._from_cpp(core_image.Image.from_buffer(
            core_tensor.Buffer.from_vector(data), width, height,
            cython.cast(core_image.ImageFormat, selected)))

    def to_buffer(self) -> bytes:
        self._require_initialized()
        buffer: core_tensor.Buffer = self._value.get().to_buffer()
        return PyBytes_FromStringAndSize(cython.cast(cython.p_const_char, buffer.data()), buffer.size())

    @staticmethod
    @cython.cfunc
    def _from_cpp(source: shared_ptr[core_image.ConstImage]) -> "Image":
        image: Image = Image.__new__(Image)
        image._value = source
        return image

    @staticmethod
    def _from_native_capsule(capsule):
        ptr: cython.p_void = PyCapsule_GetPointer(capsule, "mpds.Image")
        return Image._from_cpp(
            cython.cast(cython.pointer[shared_ptr[core_image.ConstImage]], ptr)[
                0
            ]
        )

    @property
    def width(self) -> int:
        self._require_initialized()
        return self._value.get().width()

    @property
    def height(self) -> int:
        self._require_initialized()
        return self._value.get().height()

    @property
    @cython.annotation_typing(False)
    def format(self) -> ImageFormat:
        self._require_initialized()
        return ImageFormat(cython.cast(cython.int, self._value.get().format()))

    @property
    def shape(self) -> tuple[int, ...]:
        if self.format == ImageFormat.RGB24:
            return (self.height, self.width, 3)
        return (self.height, self.width)

    @property
    def dtype(self) -> "numpy.dtype[Any]":
        self._require_initialized()
        return numpy.dtype("uint8")

    @property
    def planes(self) -> tuple[Tensor, ...]:
        self._require_initialized()
        native_planes: vector[shared_ptr[core_tensor.ConstTensor]] = (
            self._value.get().planes()
        )
        result: list[Tensor] = []
        i: cython.size_t
        for i in range(native_planes.size()):
            result.append(
                Tensor._from_native_capsule(
                    core_tensor.tensor_capsule(native_planes[i])
                )
            )
        return tuple(result)

    def __repr__(self) -> str:
        self._require_initialized()
        return f"<{type(self).__qualname__} {self.height}x{self.width}x{self.format.name} {self.dtype.name}>"

    def show(self) -> ImageViewer:
        return ImageViewer(self)

    def to_pil(self) -> "PILImage":
        with check_imports("pillow"):
            import PIL.Image

        match self.format:
            case ImageFormat.GRAY8:
                mode = "L"
            case ImageFormat.RGB24:
                mode = "RGB"
            case unsupported:
                raise NotImplementedError(unsupported)

        return PIL.Image.fromarray(numpy.asarray(self), mode=mode)

    def _repr_html_(self) -> str:
        return ViewableMixin._repr_html_(self)

    def to_tensor(self) -> Tensor:
        self._require_initialized()
        return Tensor._from_native_capsule(
            core_tensor.tensor_capsule(self._value.get().to_tensor())
        )

    def reformat(self, target) -> "Image":
        self._require_initialized()
        selected: cython.int = int(_parse_format(target))
        return Image._from_cpp(
            self._value.get().reformat(
                cython.cast(core_image.ImageFormat, selected)
            )
        )

    def __array__(
        self,
        dtype: numpy.typing.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> numpy.typing.NDArray[Any]:
        return self.to_tensor().__array__(dtype=dtype, copy=copy)
