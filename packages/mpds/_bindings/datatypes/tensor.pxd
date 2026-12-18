# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception
from cpython.pycapsule cimport PyCapsule_GetPointer
from cpython.ref cimport PyObject
# Native declarations shared by the Cython API modules.
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint64_t
from libcpp cimport bool as cpp_bool
from libcpp.memory cimport shared_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.vector cimport vector
from mpds._bindings.device cimport DeviceSpec


cdef extern from "dlpack/dlpack.h":
    ctypedef enum DLDeviceType:
        kDLCPU
        kDLCUDA

    ctypedef struct DLDevice:
        int device_type
        int device_id

    ctypedef struct DLDataType:
        uint8_t code
        uint8_t bits
        uint16_t lanes

    ctypedef struct DLTensor:
        void* data
        DLDevice device
        int ndim
        DLDataType dtype
        int64_t* shape
        int64_t* strides
        uint64_t byte_offset

    ctypedef struct DLManagedTensor:
        void (*deleter)(DLManagedTensor*)

    ctypedef struct DLManagedTensorVersioned:
        void (*deleter)(DLManagedTensorVersioned*)
        DLTensor dl_tensor


cdef extern from "<span>" namespace "std":
    cdef cppclass TensorShape "std::span<const std::int64_t>":
        size_t size() const
        const int64_t& operator[](size_t) const


cdef extern from "mpds/datatypes/buffer.hpp" namespace "mpds":
    cdef cppclass Buffer:
        @staticmethod
        Buffer from_vector(vector[uint8_t]) except +translate_exception
        const uint8_t* data() except +translate_exception
        size_t size() const

cdef extern from "mpds/datatypes/tensor.hpp" namespace "mpds":
    cdef enum TensorDTypeCode "mpds::TensorDTypeCode":
        TensorDTypeCode_Int "mpds::TensorDTypeCode::Int"
        TensorDTypeCode_UInt "mpds::TensorDTypeCode::UInt"
        TensorDTypeCode_Float "mpds::TensorDTypeCode::Float"
        TensorDTypeCode_Complex "mpds::TensorDTypeCode::Complex"
        TensorDTypeCode_Bool "mpds::TensorDTypeCode::Bool"
        TensorDTypeCode_Bytes "mpds::TensorDTypeCode::Bytes"
        TensorDTypeCode_Unicode "mpds::TensorDTypeCode::Unicode"
        TensorDTypeCode_Datetime "mpds::TensorDTypeCode::Datetime"
        TensorDTypeCode_Timedelta "mpds::TensorDTypeCode::Timedelta"

    cdef cppclass TensorDType:
        TensorDTypeCode code
        uint8_t bits
        uint16_t lanes
        size_t byte_size() const
        cpp_bool is_dlpack_compatible() const
        string to_string() except +translate_exception
        @staticmethod
        TensorDType parse(string) except +translate_exception

    cdef cppclass Tensor "mpds::Tensor":
        @staticmethod
        shared_ptr[const Tensor] from_buffer(
            Buffer, TensorDType, vector[int64_t],
            optional[vector[int64_t]], size_t
        ) except +translate_exception
        @staticmethod
        shared_ptr[const Tensor] from_dlpack(DLManagedTensor*) except +translate_exception
        @staticmethod
        shared_ptr[const Tensor] from_dlpack(DLManagedTensorVersioned*) except +translate_exception
        DLManagedTensorVersioned* to_dlpack() except +translate_exception
        DLManagedTensor* to_dlpack_legacy() except +translate_exception
        shared_ptr[const Tensor] copy(optional[DeviceSpec], bint) except +translate_exception
        Buffer to_buffer() except +translate_exception
        TensorShape shape() const
        const TensorDType& dtype() const


ctypedef const Tensor ConstTensor

cdef extern from "_bindings/python.hpp" namespace "mpds::python":
    object tensor_capsule(const shared_ptr[ConstTensor]&)
    Buffer wrap_python_buffer(PyObject*, const void*, size_t) except +translate_exception

cdef inline shared_ptr[ConstTensor] tensor_from_capsule(object capsule):
    return (<shared_ptr[ConstTensor]*>PyCapsule_GetPointer(capsule, "mpds.Tensor"))[0]
