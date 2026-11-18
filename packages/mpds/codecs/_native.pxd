from libcpp.memory cimport shared_ptr
from mpds cimport _core as core


cdef shared_ptr[core.DatasetCodecRegistry] _codec_registry(object registry) except *
