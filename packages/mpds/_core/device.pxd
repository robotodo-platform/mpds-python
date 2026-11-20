# SPDX-License-Identifier: Apache-2.0

cdef extern from "mpds/device.hpp" namespace "mpds":
    cdef enum DeviceType "mpds::DeviceType":
        DeviceType_CPU "mpds::DeviceType::CPU"
        DeviceType_CUDA "mpds::DeviceType::CUDA"
        DeviceType_WebGPU "mpds::DeviceType::WebGPU"
        DeviceType_AUTO "mpds::DeviceType::Auto"

    cdef cppclass Device "mpds::Device":
        Device() noexcept
        DeviceType type
        int index
