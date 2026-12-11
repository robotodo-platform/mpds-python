# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception
# Native declarations shared by the Cython API modules.
from cpython.ref cimport PyObject
from libcpp.memory cimport shared_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector


from mpds._bindings.dataset cimport DatasetCodecRegistry

cdef extern from "mpds/codecs/data_arraycodec.hpp" namespace "mpds::codecs":
    void register_data_arraycodec(DatasetCodecRegistry&) except +translate_exception

cdef extern from "mpds/codecs/av_gstreamer.hpp" namespace "mpds::codecs":
    void register_av_gstreamer(DatasetCodecRegistry&) except +translate_exception

cdef extern from "mpds/container/common.hpp" namespace "mpds":
    cdef enum PacketType "mpds::PacketType":
        PacketType_Key "mpds::PacketType::Key"
        PacketType_Delta "mpds::PacketType::Delta"

cdef extern from "mpds/codecs/common.hpp" namespace "mpds::codecs":
    cdef enum CodecState "mpds::codecs::CodecState":
        CodecState_Unconfigured "mpds::codecs::CodecState::Unconfigured"
        CodecState_Configured "mpds::codecs::CodecState::Configured"
        CodecState_Closed "mpds::codecs::CodecState::Closed"

cdef extern from "data_python/adapter.hpp" namespace "mpds::python":
    void register_encoder(shared_ptr[DatasetCodecRegistry], const string&,
                          const vector[string]&, PyObject*) except +translate_exception
    void register_decoder(shared_ptr[DatasetCodecRegistry], const string&,
                          const vector[string]&, PyObject*) except +translate_exception
