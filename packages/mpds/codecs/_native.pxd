from libcpp.memory cimport shared_ptr
from mpds cimport _core


cdef shared_ptr[_core.DatasetCodecRegistry] _codec_registry(object registry) except *
