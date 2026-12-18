# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import enum

import cython
import cython.cimports.mpds._bindings.dataset as core_dataset
import cython.cimports.mpds._bindings.datatypes.tensor as core_tensor
import cython.cimports.mpds._bindings.device as core_device
from cython.cimports.libc.stdint import int64_t, uint8_t
from cython.cimports.libcpp.optional import optional
from cython.cimports.libcpp.string import string
from cython.cimports.libcpp.vector import vector
from cython.cimports.cpython.bytes import PyBytes_FromStringAndSize
from cython.cimports.cpython.ref import PyObject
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


@cython.cfunc
def _from_dlpack_cpp(source: object) -> shared_ptr[core_tensor.ConstTensor]:
    capsule: object
    handle: cython.pointer[core_tensor.DLManagedTensorVersioned]
    legacy: cython.pointer[core_tensor.DLManagedTensor]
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
        return core_tensor.Tensor.from_dlpack(legacy)
    if not PyCapsule_IsValid(capsule, "dltensor_versioned"):
        raise TypeError("DLPack producer returned an invalid capsule")
    handle = cython.cast(
        cython.pointer[core_tensor.DLManagedTensorVersioned],
        PyCapsule_GetPointer(capsule, "dltensor_versioned"),
    )
    PyCapsule_SetName(capsule, "used_dltensor_versioned")
    return core_tensor.Tensor.from_dlpack(handle)


@cython.cfunc
def _from_array_interface_cpp(source: object) -> shared_ptr[core_tensor.ConstTensor]:
    iface = source.__array_interface__
    typestr: str = iface["typestr"]
    shape_tuple = tuple(int(d) for d in iface["shape"])
    byte_strides = iface.get("strides")
    data_spec = iface.get("data")

    native_dtype: core_tensor.TensorDType = core_tensor.TensorDType.parse(
        cython.cast(string, typestr)
    )
    itemsize: cython.size_t = native_dtype.byte_size()

    if not isinstance(data_spec, tuple) or len(data_spec) < 1:
        source = numpy.ascontiguousarray(source)
        iface = source.__array_interface__
        shape_tuple = tuple(int(d) for d in iface["shape"])
        byte_strides = iface.get("strides")
        data_spec = iface["data"]

    if byte_strides is not None and itemsize > 0:
        if any(s % itemsize != 0 for s in byte_strides):
            source = numpy.ascontiguousarray(source)
            iface = source.__array_interface__
            shape_tuple = tuple(int(d) for d in iface["shape"])
            byte_strides = iface.get("strides")
            data_spec = iface["data"]

    elements = 1
    for dim in shape_tuple:
        elements *= dim

    native_shape: vector[int64_t] = vector[int64_t]()
    for dim in shape_tuple:
        native_shape.push_back(dim)

    native_strides: optional[vector[int64_t]] = optional[vector[int64_t]]()
    elem_strides: vector[int64_t] = vector[int64_t]()
    min_byte = 0
    max_byte = 0
    if byte_strides is not None:
        for dim, stride in zip(shape_tuple, byte_strides):
            elem_strides.push_back(stride // itemsize if itemsize > 0 else 0)
            if elements > 0 and dim > 1:
                delta = (dim - 1) * stride
                if delta < 0:
                    min_byte += delta
                else:
                    max_byte += delta
        native_strides = elem_strides
    elif elements > 0 and itemsize > 0:
        max_byte = (elements - 1) * itemsize

    ptr_val: cython.size_t = 0
    span_bytes: cython.size_t = 0
    byte_offset: cython.size_t = 0
    if elements > 0 and itemsize > 0:
        ptr_val = cython.cast(cython.size_t, data_spec[0] + min_byte)
        byte_offset = cython.cast(cython.size_t, -min_byte)
        span_bytes = cython.cast(cython.size_t, max_byte - min_byte + itemsize)

    buf: core_tensor.Buffer = core_tensor.wrap_python_buffer(
        cython.cast(cython.pointer[PyObject], source),
        cython.cast(cython.p_const_void, ptr_val),
        span_bytes,
    )
    return core_tensor.Tensor.from_buffer(
        buf, native_dtype, native_shape, native_strides, byte_offset
    )


@cython.cclass
class Tensor:
    _value: shared_ptr[core_tensor.ConstTensor]

    def _native_capsule(self):
        self._require_initialized()
        return core_tensor.tensor_capsule(self._value)

    def __cinit__(self):
        self._value = shared_ptr[core_tensor.ConstTensor]()

    def __init__(self, source: object) -> None:
        replacement: shared_ptr[core_tensor.ConstTensor]
        if isinstance(source, Tensor):
            cython.cast(Tensor, source)._require_initialized()
            replacement = cython.cast(Tensor, source)._value
            self._value = replacement
            return
        if hasattr(source, "__array_interface__"):
            replacement = _from_array_interface_cpp(source)
            self._value = replacement
            return
        if not (hasattr(source, "__dlpack__") and hasattr(source, "__dlpack_device__")):
            try:
                mv = memoryview(source)
            except TypeError:
                raise TypeError(
                    "Tensor requires an array, buffer, or DLPack producer"
                ) from None
            replacement = _from_array_interface_cpp(numpy.asarray(mv))
            self._value = replacement
            return
        replacement = _from_dlpack_cpp(source)
        self._value = replacement

    @cython.cfunc
    def _require_initialized(self) -> cython.void:
        if self._value.get() == cython.NULL:
            raise RuntimeError("Tensor is not initialized")

    @staticmethod
    def from_dlpack(source: object) -> "Tensor":
        tensor: Tensor = Tensor.__new__(Tensor)
        tensor._value = _from_dlpack_cpp(source)
        return tensor

    @staticmethod
    def from_buffer(buffer, dtype, shape, strides=None, byte_offset=0) -> "Tensor":
        np_dtype = numpy.dtype(dtype)
        native_dtype: core_tensor.TensorDType = core_tensor.TensorDType.parse(
            cython.cast(string, np_dtype.str)
        )
        data: vector[uint8_t] = bytes(memoryview(buffer).cast("B"))
        native_shape: vector[int64_t] = vector[int64_t]()
        for dim in shape:
            native_shape.push_back(dim)
        native_strides: optional[vector[int64_t]] = optional[vector[int64_t]]()
        if strides is not None:
            stride_vec: vector[int64_t] = vector[int64_t]()
            for s in strides:
                stride_vec.push_back(s)
            native_strides = stride_vec
        return Tensor._from_cpp(
            core_tensor.Tensor.from_buffer(
                core_tensor.Buffer.from_vector(data),
                native_dtype,
                native_shape,
                native_strides,
                byte_offset,
            )
        )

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
        if not dtype.is_dlpack_compatible():
            return numpy.dtype(dtype.to_string())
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
        self._require_initialized()
        if self._value.get().dtype().is_dlpack_compatible():
            device: tuple = self.__dlpack_device__()
            if copy is False and device[0] != core_tensor.kDLCPU:
                raise ValueError("copy=False requires CPU tensor storage")
            source = self if device[0] == core_tensor.kDLCPU else self.copy(device="cpu")
            result = numpy.from_dlpack(source)
        else:
            if copy is False:
                raise ValueError("copy=False is not supported for non-DLPack tensor dtypes")
            result = numpy.ndarray(
                self.shape, dtype=self.dtype, buffer=self.to_buffer(), order="C"
            )
            result.flags.writeable = False
        if dtype is not None and numpy.dtype(dtype) != result.dtype:
            if copy is False:
                raise ValueError("copy=False cannot change tensor dtype")
            return result.astype(dtype)
        if copy is True:
            return result.copy()
        return result
