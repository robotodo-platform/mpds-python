# SPDX-License-Identifier: Apache-2.0

import enum
import abc
from typing import Any

import numpy
import numpy.typing

from mpds.viewers.base import ViewableMixin
from mpds._utils.imports import check_imports

try:
    import PIL.Image

    _PILImage = PIL.Image.Image
except ImportError:
    _PILImage = None


class ImageMode(str, enum.Enum):
    RGB = "RGB"
    L = "L"


class ProtoImage(ViewableMixin, abc.ABC):
    @property
    @abc.abstractmethod
    def mode(self) -> ImageMode: ...

    # TODO mv ProtoMPTensor?
    @property
    @abc.abstractmethod
    def shape(self) -> tuple[int, ...]: ...

    # TODO mv ProtoMPTensor?
    @property
    @abc.abstractmethod
    def dtype(self) -> numpy.dtype: ...

    # TODO mv ProtoMPTensor?
    @abc.abstractmethod
    def __array__(self, dtype=None, copy=None) -> numpy.typing.NDArray[Any]: ...

    def __dlpack__(self, **dlpack_kwds):
        return self.__array__().__dlpack__(**dlpack_kwds)
    
    def __dlpack_device__(self):
        # TODO HACK (device_type, device_id): device_type is always CPU for now
        # TODO seealso https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.array.__dlpack_device__.html
        return (1, 0)
    
    def to_ndarray(self, dtype=None, copy=None):
        return self.__array__(dtype=dtype, copy=copy)
    
    def to_pil(self):
        with check_imports("pillow"):
            import PIL.Image

        data = self.__array__()
        mode = ...

        match self.mode:
            case ImageMode.L:
                mode = "L"
            case ImageMode.RGB:
                mode = "RGB"
            case _unknown:
                raise NotImplementedError(_unknown)

        return PIL.Image.fromarray(data, mode=mode)

    def __repr__(self) -> str:
        height, width, *_ = self.shape
        return f"<{self.__class__.__qualname__} {height}x{width}x{self.mode.name} {self.dtype.name}>"
    
    def show(self, **viewer_kwds):
        # TODO impl ImageViewer
        return ImageHTMLViewer(self, **viewer_kwds)
    

# TODO mv
class ImageHTMLViewer:
    def __init__(self, image: ProtoImage):
        self._image = image

    def _repr_png_(self, **kwds):
        pil_image = self._image.to_pil()
        return pil_image._repr_png_(**kwds)

    def _repr_jpeg_(self, **kwds):
        pil_image = self._image.to_pil()
        return pil_image._repr_jpeg_(**kwds)
    
    def _repr_html_(self):
        import base64
        png_data = self._repr_png_()
        assert png_data is not None
        return f"""<img src="data:image/png;base64,{base64.b64encode(png_data).decode()}" />"""


ImageLike = ProtoImage | numpy.typing.ArrayLike | Any


class Image(ProtoImage):
    __slots__ = ("_data", "_mode")

    def __init__(
        self,
        data: ImageLike,
        mode: ImageMode | None = None,
    ):
        match data:
            case ProtoImage() as image:
                data = numpy.asarray(image)
                mode = image.mode

            case image if _PILImage is not None and isinstance(data, _PILImage):
                assert isinstance(image, _PILImage)
                # TODO better way to handle this
                data = numpy.asarray(image)
                assert mode is None
                match image.mode:
                    case "L":
                        mode = ImageMode.L
                    case "RGB":
                        mode = ImageMode.RGB
                    case _unknown:
                        raise NotImplementedError("Unsupported format", _unknown)

        self._data = data
        self._mode = mode

    @property
    def shape(self):
        # TODO refactor: DO NOT do this for arrays outside cpu
        array = numpy.asarray(self._data)

        return array.shape

    @property
    def dtype(self):
        # TODO refactor: DO NOT do this for arrays outside cpu
        array = numpy.asarray(self._data)

        return array.dtype

    @property
    def mode(self):
        if self._mode is not None:
            return self._mode

        # TODO refactor: DO NOT do this for arrays outside cpu
        array = numpy.asarray(self._data)

        match array.shape:
            case (_, _, 1):
                return ImageMode.L
            case (_, _, 3):
                return ImageMode.RGB

        raise ValueError(
            f"Array does not have a inferable mode, check shape ({array.shape})?", array
        )

    def __array__(self, dtype=None, copy=None):
        return numpy.array(
            self._data,
            dtype=dtype,
            copy=copy if copy is not None else True,
        )
