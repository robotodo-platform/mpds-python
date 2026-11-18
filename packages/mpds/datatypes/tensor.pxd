from libcpp.memory cimport shared_ptr
from mpds cimport _core as core


cdef class Tensor:
    cdef shared_ptr[core.ConstTensor] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Tensor _from_cpp(shared_ptr[core.ConstTensor] value)
