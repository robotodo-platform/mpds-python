from libcpp.memory cimport shared_ptr
from mpds cimport _core as core


cdef class Tensor:
    cdef shared_ptr[core.ConstTensor] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Tensor _from_cpp(shared_ptr[core.ConstTensor] value)


cdef class Image:
    cdef shared_ptr[core.ConstImage] _value
    cdef void _require_initialized(self) except *
    @staticmethod
    cdef Image _from_cpp(shared_ptr[core.ConstImage] source)


cdef core.Fraction _fraction(object value) except *
cdef object _python_fraction(const core.Fraction& value)


cdef class Device:
    cdef core.Device _value
