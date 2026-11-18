from mpds cimport _core as core


cdef class Device:
    cdef core.Device _value

