# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import cython
from mpds.options import set_options
from mpds_generic.display import ViewableMixin
from cython.cimports.cpython.pycapsule import (
    PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New, PyCapsule_SetName,
)
from cython.cimports.libcpp.memory import shared_ptr, make_shared
from cython.cimports.mpds import _core
from enum import IntEnum
from typing import Any, TYPE_CHECKING
import numpy as np
import numpy.typing as npt
from mpds.viewers.tensor import TensorViewer


class DataType(IntEnum):
    Bool = _core.BoolType
    Int8 = _core.Int8Type
    Int16 = _core.Int16Type
    Int32 = _core.Int32Type
    Int64 = _core.Int64Type
    UInt8 = _core.UInt8Type
    UInt16 = _core.UInt16Type
    UInt32 = _core.UInt32Type
    UInt64 = _core.UInt64Type
    Float32 = _core.Float32Type
    Float64 = _core.Float64Type
    Fraction = _core.FractionType
    String = _core.StringType
    Bytes = _core.BytesType
    Object = _core.ObjectType
    Tensor = _core.TensorType
    Image = _core.ImageType


@cython.cfunc
@cython.exceptval(check=False)
def _dlpack_capsule_destructor(capsule: object) -> cython.void:
    handle: cython.pointer[_core.DLManagedTensorVersioned]
    legacy: cython.pointer[_core.DLManagedTensor]
    if PyCapsule_IsValid(capsule, "dltensor_versioned"):
        handle = cython.cast(cython.pointer[_core.DLManagedTensorVersioned], PyCapsule_GetPointer(
            capsule, "dltensor_versioned"))
        handle.deleter(handle)
    elif PyCapsule_IsValid(capsule, "dltensor"):
        legacy = cython.cast(cython.pointer[_core.DLManagedTensor], PyCapsule_GetPointer(
            capsule, "dltensor"))
        legacy.deleter(legacy)


@cython.cclass
class Tensor:
    def __cinit__(self):
        self._value = shared_ptr[_core.ConstTensor]()

    def __init__(self, source: object) -> None:
        capsule: object
        handle: cython.pointer[_core.DLManagedTensorVersioned]
        replacement: shared_ptr[_core.ConstTensor]
        if isinstance(source, Tensor):
            cython.cast(Tensor, source)._require_initialized()
            replacement = cython.cast(Tensor, source)._value
            self._value = replacement
            return
        if not hasattr(source, "__dlpack__") or not hasattr(source, "__dlpack_device__"):
            raise TypeError("Tensor requires the DLPack array protocol")
        device_type, _ = source.__dlpack_device__()
        if device_type == _core.kDLCUDA:
            raise NotImplementedError("CUDA tensor import needs a stream-aware native bridge")
        if device_type != _core.kDLCPU:
            raise ValueError("unsupported tensor device")
        try:
            capsule = source.__dlpack__(max_version=(1, 0))
        except TypeError as error:
            # Older producers predate max_version. Retry only a rejected
            # keyword, preserving other producer errors and avoiding a copy.
            if "unexpected keyword argument 'max_version'" not in str(error):
                raise
            capsule = source.__dlpack__()
        if PyCapsule_IsValid(capsule, "dltensor"):
            legacy = cython.cast(cython.pointer[_core.DLManagedTensor], PyCapsule_GetPointer(
                capsule, "dltensor"))
            PyCapsule_SetName(capsule, "used_dltensor")
            replacement = _core.adopt_legacy_dlpack(legacy)
            self._value = replacement
            return
        if not PyCapsule_IsValid(capsule, "dltensor_versioned"):
            raise TypeError("DLPack producer returned an invalid capsule")
        handle = cython.cast(cython.pointer[_core.DLManagedTensorVersioned], PyCapsule_GetPointer(
            capsule, "dltensor_versioned"))
        PyCapsule_SetName(capsule, "used_dltensor_versioned")
        replacement = _core.adopt_dlpack(handle)
        self._value = replacement

    @cython.cfunc
    def _require_initialized(self) -> cython.void:
        if self._value.get() == cython.NULL:
            raise RuntimeError("Tensor is not initialized")

    @staticmethod
    def cast(source: object) -> Tensor:
        if isinstance(source, Tensor):
            cython.cast(Tensor, source)._require_initialized()
            return source
        from .image import Image
        if isinstance(source, Image):
            return source.tensor()
        return Tensor(source)

    @staticmethod
    @cython.cfunc
    def _from_cpp(value: shared_ptr[_core.ConstTensor]) -> Tensor:
        tensor: Tensor = Tensor.__new__(Tensor)
        tensor._value = value
        return tensor

    @staticmethod
    def _from_native_capsule(capsule):
        ptr: cython.p_void = PyCapsule_GetPointer(capsule, "mpds.Tensor")
        return Tensor._from_cpp(cython.cast(cython.pointer[shared_ptr[_core.ConstTensor]], ptr)[0])

    @property
    def shape(self) -> tuple[int, ...]:
        self._require_initialized()
        shape: _core.TensorShape = self._value.get().shape()
        return tuple(shape[i] for i in range(shape.size()))

    @property
    def dtype(self) -> "np.dtype[Any]":
        self._require_initialized()
        dtype: _core.DLDataType = self._value.get().dtype()
        if dtype.code == 6:
            result = np.dtype("bool")
        else:
            names = {0: "int", 1: "uint", 2: "float", 5: "complex"}
            if dtype.code not in names:
                raise TypeError("tensor dtype is not representable by NumPy")
            result = np.dtype(f"{names[dtype.code]}{dtype.bits}")
        return result if dtype.lanes == 1 else np.dtype((result, (dtype.lanes,)))

    def __repr__(self) -> str:
        self._require_initialized()
        dimensions = "x".join(str(size) for size in self.shape) or "()"
        return f"<{type(self).__qualname__} {dimensions} {self.dtype.name}>"

    def show(self) -> TensorViewer:
        return TensorViewer(self)

    def _repr_html_(self) -> str:
        return ViewableMixin._repr_html_(
            self, display_details=set_options.current().get("display_details", False)
        )

    @property
    def strides(self) -> tuple[int, ...]:
        self._require_initialized()
        view: cython.pointer[cython.const[_core.DLTensor]] = cython.address(self._value.get().view())
        if view.strides != cython.NULL:
            return tuple(view.strides[i] for i in range(view.ndim))
        stride = 1
        result = [0] * view.ndim
        for i in range(view.ndim - 1, -1, -1):
            result[i] = stride
            stride *= view.shape[i]
        return tuple(result)

    @property
    def device(self) -> tuple[int, int]:
        return self.__dlpack_device__()

    def __dlpack_device__(self) -> tuple[int, int]:
        self._require_initialized()
        view: cython.pointer[cython.const[_core.DLTensor]] = cython.address(self._value.get().view())
        return (view.device.device_type, view.device.device_id)

    def __dlpack__(self, stream: int | None = None, max_version: tuple[int, int] | None = None, dl_device: tuple[int, int] | None = None, copy: bool | None = None) -> object:
        handle: cython.pointer[_core.DLManagedTensorVersioned]
        device: tuple
        self._require_initialized()
        device = self.__dlpack_device__()
        if copy is True:
            raise BufferError("DLPack copying is not supported")
        if dl_device is not None and tuple(dl_device) != device:
            raise BufferError("DLPack device transfer is not supported")
        if stream is not None:
            raise ValueError("a consumer stream requires CUDA synchronization")
        if device[0] == _core.kDLCUDA:
            raise NotImplementedError("CUDA DLPack export needs a stream-aware native bridge")
        if max_version is None or tuple(max_version) < (1, 0):
            legacy = _core.export_legacy_dlpack(self._value.get()[0])
            try:
                return PyCapsule_New(legacy, "dltensor", _dlpack_capsule_destructor)
            except:
                legacy.deleter(legacy)
                raise
        handle = self._value.get().to_dlpack()
        try:
            return PyCapsule_New(handle, "dltensor_versioned", _dlpack_capsule_destructor)
        except:
            handle.deleter(handle)
            raise

    def to_cpu(self) -> Tensor:
        self._require_initialized()
        return Tensor._from_cpp(self._value.get().to_cpu())

    def __array__(self, dtype: npt.DTypeLike | None = None, copy: bool | None = None) -> npt.NDArray[Any]:
        device: tuple = self.device
        import numpy as np
        if copy is False and device[0] != _core.kDLCPU:
            raise ValueError("copy=False requires CPU tensor storage")
        source = self if device[0] == _core.kDLCPU else self.to_cpu()
        result = np.from_dlpack(source)
        if dtype is not None and np.dtype(dtype) != result.dtype:
            if copy is False:
                raise ValueError("copy=False cannot change tensor dtype")
            return result.astype(dtype)
        if copy is True:
            return result.copy()
        return result
