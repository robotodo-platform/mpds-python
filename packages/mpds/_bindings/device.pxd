# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception

from libcpp.string cimport string

cdef extern from "mpds/device.hpp" namespace "mpds":
    cdef enum DeviceType "mpds::DeviceType":
        DeviceType_CPU "mpds::DeviceType::CPU"
        DeviceType_CUDA "mpds::DeviceType::CUDA"
        DeviceType_WebGPU "mpds::DeviceType::WebGPU"
        DeviceType_AUTO "mpds::DeviceType::Auto"

    cdef cppclass DeviceSpec "mpds::DeviceSpec":
        DeviceSpec() noexcept
        DeviceType type
        int id
        @staticmethod
        DeviceSpec parse(const string&) except +translate_exception
        string serialize() except +translate_exception
