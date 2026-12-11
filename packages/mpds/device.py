# SPDX-License-Identifier: Apache-2.0
# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import enum

import cython
from cython.cimports.libcpp.string import string
import cython.cimports.mpds._bindings.device as core_device


class DeviceType(enum.IntEnum):
    CPU = cython.cast(cython.int, core_device.DeviceType_CPU)
    CUDA = cython.cast(cython.int, core_device.DeviceType_CUDA)
    WebGPU = cython.cast(cython.int, core_device.DeviceType_WebGPU)
    AUTO = cython.cast(cython.int, core_device.DeviceType_AUTO)


@cython.cclass
class DeviceSpec:
    type = cython.declare(object, visibility="readonly")
    id = cython.declare(cython.int, visibility="readonly")

    def __init__(
        self, type: DeviceType | str = DeviceType.CPU, id: int | None = None
    ):
        native: core_device.DeviceSpec
        if isinstance(type, str):
            if id is not None:
                raise TypeError("id cannot be specified with a device string")
            native = core_device.DeviceSpec.parse(cython.cast(string, type))
            self.type = DeviceType(cython.cast(cython.int, native.type))
            self.id = native.id
        else:
            self.type = DeviceType(type)
            self.id = 0 if id is None else id

    @staticmethod
    def parse(value: str) -> "DeviceSpec":
        return DeviceSpec(value)

    def serialize(self) -> str:
        native: core_device.DeviceSpec = core_device.DeviceSpec()
        native.type = cython.cast(core_device.DeviceType, cython.cast(cython.int, self.type))
        native.id = self.id
        return native.serialize()

    def __eq__(self, other):
        if not isinstance(other, DeviceSpec):
            return NotImplemented
        return (self.type, self.id) == (other.type, other.id)
