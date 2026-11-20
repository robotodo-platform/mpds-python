# SPDX-License-Identifier: Apache-2.0

import enum

import cython
import cython.cimports.mpds._core.device as core_device


class DeviceType(enum.IntEnum):
    CPU = cython.cast(cython.int, core_device.DeviceType_CPU)
    CUDA = cython.cast(cython.int, core_device.DeviceType_CUDA)
    WebGPU = cython.cast(cython.int, core_device.DeviceType_WebGPU)
    AUTO = cython.cast(cython.int, core_device.DeviceType_AUTO)


@cython.cclass
class Device:
    type = cython.declare(object, visibility="readonly")
    index = cython.declare(cython.int, visibility="readonly")

    def __init__(
        self, type: DeviceType = DeviceType.CPU, index: cython.int = 0
    ):
        self.type = DeviceType(type)
        self.index = index
