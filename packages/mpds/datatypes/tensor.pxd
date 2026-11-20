from libcpp.memory cimport shared_ptr
from mpds cimport _core


cdef class Tensor:
    cdef shared_ptr[_core.ConstTensor] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Tensor _from_cpp(shared_ptr[_core.ConstTensor] value)
