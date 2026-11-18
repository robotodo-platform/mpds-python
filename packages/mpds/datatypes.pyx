# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

from enum import IntEnum
from fractions import Fraction as _PythonFraction

from cpython.pycapsule cimport (
    PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New, PyCapsule_SetName,
)
from libc.stdint cimport int64_t
from libcpp.memory cimport shared_ptr, make_shared
from cython.operator cimport dereference as deref

from mpds cimport _core as core


# Canonical datatype identities from core.
class DataType(IntEnum):
    Bool = core.BoolType
    Int8 = core.Int8Type
    Int16 = core.Int16Type
    Int32 = core.Int32Type
    Int64 = core.Int64Type
    UInt8 = core.UInt8Type
    UInt16 = core.UInt16Type
    UInt32 = core.UInt32Type
    UInt64 = core.UInt64Type
    Float32 = core.Float32Type
    Float64 = core.Float64Type
    Fraction = core.FractionType
    String = core.StringType
    Bytes = core.BytesType
    Object = core.ObjectType
    Tensor = core.TensorType
    Image = core.ImageType


# Python protocols over native datatypes.

cdef void _dlpack_capsule_destructor(object capsule) noexcept:
    cdef core.DLManagedTensorVersioned* handle
    if PyCapsule_IsValid(capsule, "dltensor_versioned"):
        handle = <core.DLManagedTensorVersioned*>PyCapsule_GetPointer(
            capsule, "dltensor_versioned")
        handle.deleter(handle)


class ImageFormat(IntEnum):
    GRAY8 = core.Gray
    RGB24 = core.Rgb
    YUV420P = core.Yuv
    NV12 = core.Nv12
    L = GRAY8
    RGB = RGB24


cdef class Tensor:
    def __cinit__(self):
        self._value = shared_ptr[core.ConstTensor]()

    def __init__(self, source):
        cdef object capsule
        cdef core.DLManagedTensorVersioned* handle
        cdef shared_ptr[core.ConstTensor] replacement
        if isinstance(source, Tensor):
            (<Tensor>source)._require_initialized()
            replacement = (<Tensor>source)._value
            self._value = replacement
            return
        if not hasattr(source, "__dlpack__") or not hasattr(source, "__dlpack_device__"):
            raise TypeError("Tensor requires the DLPack array protocol")
        device_type, _ = source.__dlpack_device__()
        if device_type == core.kDLCUDA:
            raise NotImplementedError("CUDA tensor import needs a stream-aware native bridge")
        if device_type != core.kDLCPU:
            raise ValueError("unsupported tensor device")
        capsule = source.__dlpack__(max_version=(1, 0))
        if not PyCapsule_IsValid(capsule, "dltensor_versioned"):
            raise TypeError("DLPack producer must support versioned capsules")
        handle = <core.DLManagedTensorVersioned*>PyCapsule_GetPointer(
            capsule, "dltensor_versioned")
        PyCapsule_SetName(capsule, "used_dltensor_versioned")
        replacement = core.adopt_dlpack(handle)
        self._value = replacement

    cdef void _require_initialized(self) except *:
        if self._value.get() == NULL:
            raise RuntimeError("Tensor is not initialized")

    @staticmethod
    def cast(source):
        if isinstance(source, Tensor):
            (<Tensor>source)._require_initialized()
            return source
        if isinstance(source, Image):
            (<Image>source)._require_initialized()
            return Tensor._from_cpp(core.Tensor.cast((<Image>source)._value))
        return Tensor(source)

    @staticmethod
    cdef Tensor _from_cpp(shared_ptr[core.ConstTensor] value):
        cdef Tensor tensor = Tensor.__new__(Tensor)
        tensor._value = value
        return tensor

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.Tensor")
        return Tensor._from_cpp((<shared_ptr[core.ConstTensor]*>ptr)[0])

    @property
    def shape(self):
        self._require_initialized()
        cdef const core.DLTensor* view = &self._value.get().view()
        return tuple(view.shape[i] for i in range(view.ndim))

    @property
    def strides(self):
        self._require_initialized()
        cdef const core.DLTensor* view = &self._value.get().view()
        if view.strides != NULL:
            return tuple(view.strides[i] for i in range(view.ndim))
        stride = 1
        result = [0] * view.ndim
        for i in range(view.ndim - 1, -1, -1):
            result[i] = stride
            stride *= view.shape[i]
        return tuple(result)

    @property
    def device(self):
        return self.__dlpack_device__()

    def __dlpack_device__(self):
        self._require_initialized()
        cdef const core.DLTensor* view = &self._value.get().view()
        return (view.device.device_type, view.device.device_id)

    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        cdef core.DLManagedTensorVersioned* handle
        cdef tuple device
        self._require_initialized()
        device = self.__dlpack_device__()
        if max_version is not None and tuple(max_version) < (1, 0):
            raise BufferError("DLPack 1.0 is required")
        if copy is True:
            raise BufferError("DLPack copying is not supported")
        if dl_device is not None and tuple(dl_device) != device:
            raise BufferError("DLPack device transfer is not supported")
        if stream is not None:
            raise ValueError("a consumer stream requires CUDA synchronization")
        if device[0] == core.kDLCUDA:
            raise NotImplementedError("CUDA DLPack export needs a stream-aware native bridge")
        handle = self._value.get().to_dlpack()
        try:
            return PyCapsule_New(handle, "dltensor_versioned", _dlpack_capsule_destructor)
        except:
            handle.deleter(handle)
            raise

    def to_cpu(self):
        self._require_initialized()
        return Tensor._from_cpp(self._value.get().to_cpu())

    def __array__(self, dtype=None, copy=None):
        cdef tuple device = self.device
        import numpy as np
        if copy is False and device[0] != core.kDLCPU:
            raise ValueError("copy=False requires CPU tensor storage")
        source = self if device[0] == core.kDLCPU else self.to_cpu()
        result = np.from_dlpack(source)
        if dtype is not None and np.dtype(dtype) != result.dtype:
            if copy is False:
                raise ValueError("copy=False cannot change tensor dtype")
            return result.astype(dtype)
        if copy is True:
            return result.copy()
        return result


cdef class Image:
    def __cinit__(self):
        self._value = shared_ptr[core.ConstImage]()

    def __init__(self):
        if type(self) is Image:
            raise TypeError("Image is abstract; construct TensorImage instead")

    cdef void _require_initialized(self) except *:
        if self._value.get() == NULL:
            raise RuntimeError("Image is not initialized")

    @staticmethod
    def cast(source):
        if isinstance(source, Image):
            (<Image>source)._require_initialized()
            return source
        cdef Tensor tensor = Tensor.cast(source)
        return Image._from_cpp(core.Image.cast(tensor._value))

    @staticmethod
    cdef Image _from_cpp(shared_ptr[core.ConstImage] source):
        cdef Image image = Image.__new__(Image)
        image._value = source
        return image

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.Image")
        return Image._from_cpp((<shared_ptr[core.ConstImage]*>ptr)[0])

    @property
    def width(self):
        self._require_initialized()
        return self._value.get().width()

    @property
    def height(self):
        self._require_initialized()
        return self._value.get().height()

    @property
    def format(self):
        self._require_initialized()
        return ImageFormat(self._value.get().format())

    def tensor(self):
        self._require_initialized()
        return Tensor._from_cpp(self._value.get().tensor())

    def __array__(self, dtype=None, copy=None):
        return self.tensor().__array__(dtype=dtype, copy=copy)


cdef class TensorImage(Image):
    def __init__(self, source, format=None):
        cdef Tensor tensor = Tensor.cast(source)
        cdef int selected_format
        if format is None:
            self._value = make_shared[core.TensorImage](tensor._value)
        else:
            selected_format = int(ImageFormat(format))
            self._value = make_shared[core.TensorImage](
                tensor._value, <core.ImageFormat>selected_format
            )


cdef core.Fraction _fraction(object value) except *:
    if not isinstance(value, _PythonFraction):
        raise TypeError("expected fractions.Fraction")
    return core.Fraction(value.numerator, value.denominator)


cdef object _python_fraction(const core.Fraction& value):
    return _PythonFraction(value.numerator(), value.denominator())


class DeviceType(IntEnum):
    CPU = core.CPU
    CUDA = core.CUDA
    WebGPU = core.WebGPU


cdef class Device:
    def __init__(self, type=DeviceType.CPU, int index=0):
        self._value = core.Device()
        self._value.type = <core.DeviceType><int>DeviceType(type)
        self._value.index = index

    @property
    def type(self):
        return DeviceType(self._value.type)

    @property
    def index(self):
        return self._value.index
