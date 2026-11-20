# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

from enum import IntEnum

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_New
from cpython.ref cimport PyObject
from libc.stdint cimport uint8_t
from libc.stddef cimport size_t
from libcpp.memory cimport shared_ptr, make_shared
from libcpp.string cimport string
from libcpp.vector cimport vector
from cython.operator cimport dereference as deref

from mpds cimport _core
from mpds._bindings.fraction cimport _fraction, _python_fraction
from mpds.datatypes.tensor import DataType


cdef extern from "data_python/adapter.hpp" namespace "mpds::python":
    void register_encoder "mpds::python::register_encoder"(
        shared_ptr[_core.DatasetCodecRegistry], const string&,
        const vector[string]&, PyObject*) except +
    void register_decoder "mpds::python::register_decoder"(
        shared_ptr[_core.DatasetCodecRegistry], const string&,
        const vector[string]&, PyObject*) except +


class PacketType(IntEnum):
    Key = _core.PacketKey
    Delta = _core.PacketDelta


class CodecState(IntEnum):
    Unconfigured = _core.CodecUnconfigured
    Configured = _core.CodecConfigured
    Closed = _core.CodecClosed


cdef class DataConfig:
    cdef _core.DataConfig _value

    def __cinit__(self):
        self._value = _core.DataConfig()

    def __init__(self, str codec_uri, bytes codec_privdata=b""):
        cdef string raw = codec_privdata
        self._value.codec_uri = codec_uri
        self._value.codec_privdata.assign(
            <const uint8_t*>raw.data(), <const uint8_t*>raw.data() + raw.size()
        )

    @property
    def codec_uri(self):
        return self._value.codec_uri

    @codec_uri.setter
    def codec_uri(self, str uri):
        self._value.codec_uri = uri

    @property
    def codec_privdata(self):
        cdef size_t size = self._value.codec_privdata.size()
        return PyBytes_FromStringAndSize(<const char*>self._value.codec_privdata.data(), size)

    @codec_privdata.setter
    def codec_privdata(self, bytes data):
        cdef string raw = data
        self._value.codec_privdata.assign(
            <const uint8_t*>raw.data(), <const uint8_t*>raw.data() + raw.size()
        )

    @staticmethod
    cdef DataConfig _from_cpp(const _core.DataConfig& native):
        cdef DataConfig result = DataConfig.__new__(DataConfig)
        result._value = native
        return result


cdef class Packet:
    cdef _core.Packet _value

    def __cinit__(self):
        self._value = _core.Packet()

    def __init__(self, bytes data, timestamp,
                 duration=None, type=PacketType.Key,
                 decode_timestamp=None, decode_duration=None):
        cdef string raw = data
        self._value.data.assign(
            <const uint8_t*>raw.data(), <const uint8_t*>raw.data() + raw.size()
        )
        self._value.timestamp = _fraction(timestamp)
        self._value.type = <_core.PacketType><int>PacketType(type)
        if duration is not None:
            self._value.duration = _fraction(duration)
        if decode_timestamp is not None:
            self._value.decode_timestamp = _fraction(decode_timestamp)
        if decode_duration is not None:
            self._value.decode_duration = _fraction(decode_duration)

    @property
    def data(self):
        cdef size_t size = self._value.data.size()
        return PyBytes_FromStringAndSize(<const char*>self._value.data.data(), size)

    @data.setter
    def data(self, bytes data):
        cdef string raw = data
        self._value.data.assign(
            <const uint8_t*>raw.data(), <const uint8_t*>raw.data() + raw.size()
        )

    @property
    def timestamp(self):
        return _python_fraction(self._value.timestamp)

    @timestamp.setter
    def timestamp(self, timestamp):
        self._value.timestamp = _fraction(timestamp)

    @property
    def duration(self):
        if not self._value.duration.has_value():
            return None
        cdef _core.Fraction t = self._value.duration.value()
        return _python_fraction(t)

    @duration.setter
    def duration(self, duration):
        if duration is None:
            self._value.duration.reset()
        else:
            self._value.duration = _fraction(duration)

    @property
    def type(self):
        return PacketType(self._value.type)

    @type.setter
    def type(self, type):
        self._value.type = <_core.PacketType><int>PacketType(type)

    @property
    def decode_timestamp(self):
        if not self._value.decode_timestamp.has_value():
            return None
        cdef _core.Fraction t = self._value.decode_timestamp.value()
        return _python_fraction(t)

    @decode_timestamp.setter
    def decode_timestamp(self, timestamp):
        if timestamp is None:
            self._value.decode_timestamp.reset()
        else:
            self._value.decode_timestamp = _fraction(timestamp)

    @property
    def decode_duration(self):
        if not self._value.decode_duration.has_value():
            return None
        cdef _core.Fraction t = self._value.decode_duration.value()
        return _python_fraction(t)

    @decode_duration.setter
    def decode_duration(self, duration):
        if duration is None:
            self._value.decode_duration.reset()
        else:
            self._value.decode_duration = _fraction(duration)

    @staticmethod
    cdef Packet _from_cpp(const _core.Packet& native):
        cdef Packet result = Packet.__new__(Packet)
        result._value = native
        return result


cdef class EncodedDataSample:
    cdef _core.EncodedDataSample _value

    def __cinit__(self):
        self._value = _core.EncodedDataSample()

    def __init__(self, DataConfig config=None, Packet packet=None):
        if config is not None:
            self._value.config = config._value
        if packet is not None:
            self._value.packet = packet._value

    @property
    def config(self):
        if not self._value.config.has_value():
            return None
        return DataConfig._from_cpp(self._value.config.value())

    @config.setter
    def config(self, DataConfig config):
        if config is None:
            self._value.config.reset()
        else:
            self._value.config = config._value

    @property
    def packet(self):
        if not self._value.packet.has_value():
            return None
        return Packet._from_cpp(self._value.packet.value())

    @packet.setter
    def packet(self, Packet packet):
        if packet is None:
            self._value.packet.reset()
        else:
            self._value.packet = packet._value

    def _native_capsule(self):
        return PyCapsule_New(<void*>&self._value, "mpds.EncodedDataSample", NULL)

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.EncodedDataSample")
        cdef EncodedDataSample result = EncodedDataSample.__new__(EncodedDataSample)
        result._value = (<_core.EncodedDataSample*>ptr)[0]
        return result


cdef class DataSample:
    cdef _core.DataSample _value

    def __cinit__(self):
        self._value = _core.DataSample()

    def __init__(self, value, timestamp, duration=None):
        self._value.value = _core.python_value(<PyObject*>value)
        self._value.timestamp = _fraction(timestamp)
        if duration is not None:
            self._value.duration = _fraction(duration)

    @property
    def value(self):
        return _core.to_python_value(self._value.value)

    @value.setter
    def value(self, value):
        self._value.value = _core.python_value(<PyObject*>value)

    @property
    def timestamp(self):
        return _python_fraction(self._value.timestamp)

    @timestamp.setter
    def timestamp(self, timestamp):
        self._value.timestamp = _fraction(timestamp)

    @property
    def duration(self):
        if not self._value.duration.has_value():
            return None
        cdef _core.Fraction t = self._value.duration.value()
        return _python_fraction(t)

    @duration.setter
    def duration(self, duration):
        if duration is None:
            self._value.duration.reset()
        else:
            self._value.duration = _fraction(duration)

    def _native_capsule(self):
        return PyCapsule_New(<void*>&self._value, "mpds.DataSample", NULL)

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.DataSample")
        cdef DataSample result = DataSample.__new__(DataSample)
        result._value = (<_core.DataSample*>ptr)[0]
        return result


cdef class DatasetCodecRegistry:
    cdef shared_ptr[_core.DatasetCodecRegistry] _registry

    def __cinit__(self):
        self._registry = make_shared[_core.DatasetCodecRegistry](False)
        _core.register_data_arraycodec(deref(self._registry))
        _core.register_av_gstreamer(deref(self._registry))
        from mpds.codecs.data_json import register_codecs as register_json_codecs
        from mpds.codecs.data_numpy import register_codecs as register_numpy_codecs
        register_json_codecs(self)
        register_numpy_codecs(self)

    def register_encoder(self, str name, codec, codecs):
        from mpds.codecs.common import PythonDataEncoder
        if not isinstance(codec, type) or not issubclass(codec, PythonDataEncoder):
            raise TypeError("encoder must inherit from PythonDataEncoder")
        register_encoder(self._registry, name, codecs, <PyObject*>codec)

    def register_decoder(self, str name, codec, codecs):
        from mpds.codecs.common import PythonDataDecoder
        if not isinstance(codec, type) or not issubclass(codec, PythonDataDecoder):
            raise TypeError("decoder must inherit from PythonDataDecoder")
        register_decoder(self._registry, name, codecs, <PyObject*>codec)

    def register_default_encoder(self, category, str selector):
        self._registry.get().register_default_encoder(
            <_core.DataType><int>DataType(category), selector)

    def register_default_decoder(self, category, str selector):
        self._registry.get().register_default_decoder(
            <_core.DataType><int>DataType(category), selector)


cdef shared_ptr[_core.DatasetCodecRegistry] _codec_registry(object registry) except *:
    if registry is None:
        registry = DatasetCodecRegistry()
    cdef DatasetCodecRegistry native = registry
    return native._registry
