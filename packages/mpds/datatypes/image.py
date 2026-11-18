# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import cython
from mpds.options import mp_set_options
from mpds_generic.display import ViewableMixin
from cython.cimports.cpython.pycapsule import (
    PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New, PyCapsule_SetName,
)
from cython.cimports.libcpp.memory import shared_ptr, make_shared
from cython.cimports.mpds import _core as core
from enum import IntEnum
from typing import Any, TYPE_CHECKING
import numpy as np
import numpy.typing as npt
from cython.cimports.mpds.datatypes.tensor import Tensor
from mpds.viewers.image import ImageViewer

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


class ImageFormat(IntEnum):
    GRAY8 = core.Gray
    RGB24 = core.Rgb
    YUV420P = core.Yuv
    NV12 = core.Nv12
    L = GRAY8
    RGB = RGB24


@cython.cclass
class Image:
    def __cinit__(self):
        self._value = shared_ptr[core.ConstImage]()

    def __init__(self) -> None:
        if type(self) is Image:
            raise TypeError("Image is abstract; construct TensorImage instead")

    @cython.cfunc
    def _require_initialized(self) -> cython.void:
        if self._value.get() == cython.NULL:
            raise RuntimeError("Image is not initialized")

    @staticmethod
    def cast(source: object) -> Image:
        if isinstance(source, Image):
            cython.cast(Image, source)._require_initialized()
            return source
        tensor: Tensor = Tensor.cast(source)
        return Image._from_cpp(core.Image.cast(tensor._value))

    @staticmethod
    @cython.cfunc
    def _from_cpp(source: shared_ptr[core.ConstImage]) -> Image:
        image: Image = Image.__new__(Image)
        image._value = source
        return image

    @staticmethod
    def _from_native_capsule(capsule):
        ptr: cython.p_void = PyCapsule_GetPointer(capsule, "mpds.Image")
        return Image._from_cpp(cython.cast(cython.pointer[shared_ptr[core.ConstImage]], ptr)[0])

    @property
    def width(self) -> int:
        self._require_initialized()
        return self._value.get().width()

    @property
    def height(self) -> int:
        self._require_initialized()
        return self._value.get().height()

    @property
    def format(self) -> ImageFormat:
        self._require_initialized()
        return ImageFormat(self._value.get().format())

    @property
    def shape(self) -> tuple[int, ...]:
        if self.format == ImageFormat.GRAY8:
            return (self.height, self.width)
        return (self.height, self.width, 3)

    @property
    def dtype(self) -> "np.dtype[Any]":
        self._require_initialized()
        return np.dtype("uint8")

    def __repr__(self) -> str:
        self._require_initialized()
        return f"<{type(self).__qualname__} {self.height}x{self.width}x{self.format.name} {self.dtype.name}>"

    def show(self) -> ImageViewer:
        return ImageViewer(self)

    def to_pil(self) -> "PILImage":
        return self.show().to_pil()

    def _repr_html_(self) -> str:
        return ViewableMixin._repr_html_(
            self, display_details=mp_set_options.current().get("display_details", False)
        )

    def tensor(self) -> Tensor:
        self._require_initialized()
        return Tensor._from_cpp(self._value.get().tensor())

    def __array__(self, dtype: npt.DTypeLike | None = None, copy: bool | None = None) -> npt.NDArray[Any]:
        return self.tensor().__array__(dtype=dtype, copy=copy)


@cython.cclass
class TensorImage(Image):
    def __init__(self, source: object, format: ImageFormat | None = None) -> None:
        tensor: Tensor = Tensor.cast(source)
        selected_format: cython.int
        if format is None:
            self._value = make_shared[core.TensorImage](tensor._value)
        else:
            selected_format = int(ImageFormat(format))
            self._value = make_shared[core.TensorImage](
                tensor._value, cython.cast(core.ImageFormat, selected_format)
            )


