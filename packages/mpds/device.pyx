from enum import IntEnum

from mpds cimport _core


class DeviceType(IntEnum):
    CPU = _core.CPU
    CUDA = _core.CUDA
    WebGPU = _core.WebGPU
    AUTO = _core.Auto


cdef class Device:
    def __init__(self, type=DeviceType.CPU, int index=0):
        self._value = _core.Device()
        self._value.type = <_core.DeviceType><int>DeviceType(type)
        self._value.index = index

    @property
    def type(self):
        return DeviceType(self._value.type)

    @property
    def index(self):
        return self._value.index
