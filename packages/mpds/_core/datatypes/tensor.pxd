# SPDX-License-Identifier: Apache-2.0
from cpython.pycapsule cimport PyCapsule_GetPointer
# Native declarations shared by the Cython API modules.
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint64_t
from libcpp.memory cimport shared_ptr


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


cdef extern from "<span>" namespace "std":
    cdef cppclass TensorShape "std::span<const std::int64_t>":
        size_t size() const
        const int64_t& operator[](size_t) const


cdef extern from "mpds/datatypes/tensor.hpp" namespace "mpds":
    cdef cppclass Tensor "mpds::Tensor":
        @staticmethod
        shared_ptr[const Tensor] from_dlpack(DLManagedTensor*) except +
        @staticmethod
        shared_ptr[const Tensor] from_dlpack(DLManagedTensorVersioned*) except +
        DLManagedTensorVersioned* to_dlpack() except +
        DLManagedTensor* to_legacy_dlpack() except +
        shared_ptr[const Tensor] to_cpu() except +
        TensorShape shape() const
        DLDataType dtype() const
        const DLTensor& view() const


ctypedef const Tensor ConstTensor

cdef extern from "_core/python.hpp" namespace "mpds::python":
    object tensor_capsule(const shared_ptr[ConstTensor]&)

cdef inline shared_ptr[ConstTensor] tensor_from_capsule(object capsule):
    return (<shared_ptr[ConstTensor]*>PyCapsule_GetPointer(capsule, "mpds.Tensor"))[0]
