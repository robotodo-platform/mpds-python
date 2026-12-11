# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

from typing import Any, TYPE_CHECKING

import enum

import cython
import cython.cimports.mpds._bindings.datatypes.image as core_image
import numpy
import numpy.typing

from cython.cimports.cpython.pycapsule import (
    PyCapsule_GetPointer,
)
from cython.cimports.libcpp.memory import shared_ptr, make_shared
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


@cython.cclass
class Image:
    _value: shared_ptr[core_image.ConstImage]

    def _native_capsule(self):
        self._require_initialized()
        return core_image.image_capsule(self._value)

    def __cinit__(self):
        self._value = shared_ptr[core_image.ConstImage]()

    def __init__(self) -> None:
        if type(self) is Image:
            raise TypeError("Image is abstract; construct TensorImage instead")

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
            selected = cython.cast(core_image.ImageFormat, cython.cast(cython.int, ImageFormat(format)))
        return Image._from_cpp(core_image.Image.from_tensor(native_tensor, selected))

    @staticmethod
    def from_buffer(buffer, width: int, height: int, format) -> "Image":
        data: vector[uint8_t] = bytes(buffer)
        selected: cython.int = int(ImageFormat(format))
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

    def __array__(
        self,
        dtype: numpy.typing.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> numpy.typing.NDArray[Any]:
        return self.to_tensor().__array__(dtype=dtype, copy=copy)


@cython.cclass
class TensorImage(Image):
    @cython.annotation_typing(False)
    @cython.locals(
        native_tensor=shared_ptr[core_tensor.ConstTensor],
        selected_format=cython.int,
    )
    def __init__(
        self, source: object, format: ImageFormat | None = None
    ) -> None:
        native_tensor: shared_ptr[core_tensor.ConstTensor] = (
            core_tensor.tensor_from_capsule(
                Tensor(source)._native_capsule()
            )
        )
        selected_format: cython.int
        if format is None:
            self._value = make_shared[core_image.TensorImage](native_tensor)
        else:
            selected_format = int(ImageFormat(format))
            self._value = make_shared[core_image.TensorImage](
                native_tensor,
                cython.cast(core_image.ImageFormat, selected_format),
            )
