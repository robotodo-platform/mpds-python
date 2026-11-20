from libcpp.memory cimport shared_ptr
from mpds cimport _core


cdef class Image:
    cdef shared_ptr[_core.ConstImage] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Image _from_cpp(shared_ptr[_core.ConstImage] source)
