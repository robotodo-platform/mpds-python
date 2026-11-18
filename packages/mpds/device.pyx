from enum import IntEnum

from mpds cimport _core as core


class DeviceType(IntEnum):
    CPU = core.CPU
    CUDA = core.CUDA
    WebGPU = core.WebGPU


cdef class Device:
    def __init__(self, type=DeviceType.CPU, int index=0):
        self._value = core.Device()
        self._value.type = <core.DeviceType><int>DeviceType(type)
        self._value.index = index

    @property
    def type(self):
        return DeviceType(self._value.type)

    @property
    def index(self):
        return self._value.index
