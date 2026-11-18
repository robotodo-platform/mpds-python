from libcpp.memory cimport shared_ptr
from mpds cimport _core as core


cdef class Image:
    cdef shared_ptr[core.ConstImage] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Image _from_cpp(shared_ptr[core.ConstImage] source)
