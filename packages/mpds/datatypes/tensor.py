# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import enum

import cython
import cython.cimports.mpds._bindings.dataset as core_dataset
import cython.cimports.mpds._bindings.datatypes.tensor as core_tensor
import cython.cimports.mpds._bindings.device as core_device
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.string import string
from cython.cimports.cpython.bytes import PyBytes_FromStringAndSize
from mpds.device import DeviceSpec
from mpds_generic.display import ViewableMixin
from cython.cimports.cpython.pycapsule import (
    PyCapsule_GetPointer,
    PyCapsule_IsValid,
    PyCapsule_New,
    PyCapsule_SetName,
)
from cython.cimports.libcpp.memory import shared_ptr
from typing import Any
import numpy
import numpy.typing
from mpds.viewers.tensor import TensorViewer


class DataType(enum.IntEnum):
    Bool = cython.cast(cython.int, core_dataset.DataType_Bool)
    Int8 = cython.cast(cython.int, core_dataset.DataType_Int8)
    Int16 = cython.cast(cython.int, core_dataset.DataType_Int16)
    Int32 = cython.cast(cython.int, core_dataset.DataType_Int32)
    Int64 = cython.cast(cython.int, core_dataset.DataType_Int64)
    UInt8 = cython.cast(cython.int, core_dataset.DataType_UInt8)
    UInt16 = cython.cast(cython.int, core_dataset.DataType_UInt16)
    UInt32 = cython.cast(cython.int, core_dataset.DataType_UInt32)
    UInt64 = cython.cast(cython.int, core_dataset.DataType_UInt64)
    Float32 = cython.cast(cython.int, core_dataset.DataType_Float32)
    Float64 = cython.cast(cython.int, core_dataset.DataType_Float64)
    Fraction = cython.cast(cython.int, core_dataset.DataType_Fraction)
    String = cython.cast(cython.int, core_dataset.DataType_String)
    Bytes = cython.cast(cython.int, core_dataset.DataType_Bytes)
    Object = cython.cast(cython.int, core_dataset.DataType_Object)
    Tensor = cython.cast(cython.int, core_dataset.DataType_Tensor)
    Image = cython.cast(cython.int, core_dataset.DataType_Image)


@cython.cfunc
@cython.exceptval(check=False)
def _dlpack_capsule_destructor(capsule: object) -> cython.void:
    handle: cython.pointer[core_tensor.DLManagedTensorVersioned]
    legacy: cython.pointer[core_tensor.DLManagedTensor]
    if PyCapsule_IsValid(capsule, "dltensor_versioned"):
        handle = cython.cast(
            cython.pointer[core_tensor.DLManagedTensorVersioned],
            PyCapsule_GetPointer(capsule, "dltensor_versioned"),
        )
        handle.deleter(handle)
    elif PyCapsule_IsValid(capsule, "dltensor"):
        legacy = cython.cast(
            cython.pointer[core_tensor.DLManagedTensor],
            PyCapsule_GetPointer(capsule, "dltensor"),
        )
        legacy.deleter(legacy)


@cython.cclass
class Tensor:
    _value: shared_ptr[core_tensor.ConstTensor]

    def _native_capsule(self):
        self._require_initialized()
        return core_tensor.tensor_capsule(self._value)

    def __cinit__(self):
        self._value = shared_ptr[core_tensor.ConstTensor]()

    def __init__(self, source: object) -> None:
        capsule: object
        handle: cython.pointer[core_tensor.DLManagedTensorVersioned]
        replacement: shared_ptr[core_tensor.ConstTensor]
        if isinstance(source, Tensor):
            cython.cast(Tensor, source)._require_initialized()
            replacement = cython.cast(Tensor, source)._value
            self._value = replacement
            return
        if not hasattr(source, "__dlpack__") or not hasattr(
            source, "__dlpack_device__"
        ):
            raise TypeError("Tensor requires the DLPack array protocol")
        device_type, _ = source.__dlpack_device__()
        if device_type == core_tensor.kDLCUDA:
            raise NotImplementedError(
                "CUDA tensor import needs a stream-aware native bridge"
            )
        if device_type != core_tensor.kDLCPU:
            raise ValueError("unsupported tensor device")
        try:
            capsule = source.__dlpack__(max_version=(1, 0))
        except TypeError:
            # Older producers may not accept max_version.
            capsule = source.__dlpack__()
        if PyCapsule_IsValid(capsule, "dltensor"):
            legacy = cython.cast(
                cython.pointer[core_tensor.DLManagedTensor],
                PyCapsule_GetPointer(capsule, "dltensor"),
            )
            PyCapsule_SetName(capsule, "used_dltensor")
            replacement = core_tensor.Tensor.from_dlpack(legacy)
            self._value = replacement
            return
        if not PyCapsule_IsValid(capsule, "dltensor_versioned"):
            raise TypeError("DLPack producer returned an invalid capsule")
        handle = cython.cast(
            cython.pointer[core_tensor.DLManagedTensorVersioned],
            PyCapsule_GetPointer(capsule, "dltensor_versioned"),
        )
        PyCapsule_SetName(capsule, "used_dltensor_versioned")
        replacement = core_tensor.Tensor.from_dlpack(handle)
        self._value = replacement

    @cython.cfunc
    def _require_initialized(self) -> cython.void:
        if self._value.get() == cython.NULL:
            raise RuntimeError("Tensor is not initialized")

    @staticmethod
    def from_dlpack(source: object) -> "Tensor":
        return Tensor(source)

    @staticmethod
    def from_buffer(buffer, dtype, shape, strides=None, byte_offset=0) -> "Tensor":
        dtype = numpy.dtype(dtype)
        byte_strides = None if strides is None else tuple(s * dtype.itemsize for s in strides)
        return Tensor(numpy.ndarray(shape, dtype=dtype, buffer=buffer,
                                    offset=byte_offset, strides=byte_strides))

    @staticmethod
    @cython.cfunc
    def _from_cpp(value: shared_ptr[core_tensor.ConstTensor]) -> "Tensor":
        tensor: Tensor = Tensor.__new__(Tensor)
        tensor._value = value
        return tensor

    @staticmethod
    def _from_native_capsule(capsule):
        ptr: cython.p_void = PyCapsule_GetPointer(capsule, "mpds.Tensor")
        return Tensor._from_cpp(
            cython.cast(
                cython.pointer[shared_ptr[core_tensor.ConstTensor]], ptr
            )[0]
        )

    @property
    def shape(self) -> tuple[int, ...]:
        self._require_initialized()
        shape: core_tensor.TensorShape = self._value.get().shape()
        return tuple(shape[i] for i in range(shape.size()))

    @property
    def dtype(self) -> "numpy.dtype[Any]":
        self._require_initialized()
        dtype: core_tensor.TensorDType = self._value.get().dtype()
        if dtype.code == core_tensor.TensorDTypeCode_Bool:
            result = numpy.dtype("bool")
        else:
            names = {core_tensor.TensorDTypeCode_Int: "int",
                     core_tensor.TensorDTypeCode_UInt: "uint",
                     core_tensor.TensorDTypeCode_Float: "float",
                     core_tensor.TensorDTypeCode_Complex: "complex"}
            if dtype.code not in names:
                raise TypeError("tensor dtype is not representable by NumPy")
            result = numpy.dtype(f"{names[dtype.code]}{dtype.bits}")
        return (
            result
            if dtype.lanes == 1
            else numpy.dtype((result, (dtype.lanes,)))
        )

    def __repr__(self) -> str:
        self._require_initialized()
        dimensions = "x".join(str(size) for size in self.shape) or "()"
        return f"<{type(self).__qualname__} {dimensions} {self.dtype.name}>"

    def show(self) -> TensorViewer:
        return TensorViewer(self)

    def _repr_html_(self) -> str:
        return ViewableMixin._repr_html_(self)

    @property
    def strides(self) -> tuple[int, ...]:
        self._require_initialized()
        handle: cython.pointer[core_tensor.DLManagedTensorVersioned] = self._value.get().to_dlpack()
        try:
            view: cython.pointer[core_tensor.DLTensor] = cython.address(handle.dl_tensor)
            if view.strides != cython.NULL:
                return tuple(view.strides[i] for i in range(view.ndim))
            stride = 1
            result = [0] * view.ndim
            for i in range(view.ndim - 1, -1, -1):
                result[i] = stride
                stride *= view.shape[i]
            return tuple(result)
        finally:
            handle.deleter(handle)

    @property
    def device(self) -> tuple[int, int]:
        return self.__dlpack_device__()

    def __dlpack_device__(self) -> tuple[int, int]:
        self._require_initialized()
        handle: cython.pointer[core_tensor.DLManagedTensorVersioned] = self._value.get().to_dlpack()
        try:
            return (handle.dl_tensor.device.device_type, handle.dl_tensor.device.device_id)
        finally:
            handle.deleter(handle)

    def __dlpack__(
        self,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> object:
        handle: cython.pointer[core_tensor.DLManagedTensorVersioned]
        device: tuple
        self._require_initialized()
        device = self.__dlpack_device__()
        if copy is True:
            raise BufferError("DLPack copying is not supported")
        if dl_device is not None and tuple(dl_device) != device:
            raise BufferError("DLPack device transfer is not supported")
        if stream is not None:
            raise ValueError("a consumer stream requires CUDA synchronization")
        if device[0] == core_tensor.kDLCUDA:
            raise NotImplementedError(
                "CUDA DLPack export needs a stream-aware native bridge"
            )
        if max_version is None or tuple(max_version) < (1, 0):
            legacy = self._value.get().to_dlpack_legacy()
            try:
                return PyCapsule_New(
                    legacy, "dltensor", _dlpack_capsule_destructor
                )
            except:
                legacy.deleter(legacy)
                raise
        handle = self._value.get().to_dlpack()
        try:
            return PyCapsule_New(
                handle, "dltensor_versioned", _dlpack_capsule_destructor
            )
        except:
            handle.deleter(handle)
            raise

    def copy(self, device=None, deep: bool = False) -> "Tensor":
        self._require_initialized()
        target: optional[core_device.DeviceSpec] = optional[core_device.DeviceSpec]()
        if device is not None:
            if not isinstance(device, DeviceSpec):
                device = DeviceSpec(device)
            target = core_device.DeviceSpec.parse(cython.cast(string, device.serialize()))
        return Tensor._from_cpp(self._value.get().copy(target, deep))

    def to_buffer(self) -> bytes:
        self._require_initialized()
        buffer: core_tensor.Buffer = self._value.get().to_buffer()
        return PyBytes_FromStringAndSize(cython.cast(cython.p_const_char, buffer.data()), buffer.size())

    def __array__(
        self,
        dtype: numpy.typing.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> numpy.typing.NDArray[Any]:
        device: tuple = self.device
        if copy is False and device[0] != core_tensor.kDLCPU:
            raise ValueError("copy=False requires CPU tensor storage")
        source = self if device[0] == core_tensor.kDLCPU else self.copy(device="cpu")
        result = numpy.from_dlpack(source)
        if dtype is not None and numpy.dtype(dtype) != result.dtype:
            if copy is False:
                raise ValueError("copy=False cannot change tensor dtype")
            return result.astype(dtype)
        if copy is True:
            return result.copy()
        return result
