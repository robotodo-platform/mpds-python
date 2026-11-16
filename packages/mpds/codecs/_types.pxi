# Cython views of mpds-core's codec value structs; no duplicated Python models.
from libcpp.optional cimport optional as cppoptional


cdef extern from "mpds/container/common.hpp" namespace "mpds":
    cdef enum CppPacketType "mpds::PacketType":
        CppPacketKey "mpds::PacketType::Key"
        CppPacketDelta "mpds::PacketType::Delta"

    cdef cppclass CppPacket "mpds::Packet":
        CppPacket() noexcept
        vector[uint8_t] data
        CppFraction timestamp
        cppoptional[CppFraction] duration
        CppPacketType type
        cppoptional[CppFraction] decode_timestamp


cdef extern from "mpds/codecs/common.hpp" namespace "mpds::codecs":
    cdef enum CppCodecState "mpds::codecs::CodecState":
        CppUnconfigured "mpds::codecs::CodecState::Unconfigured"
        CppConfigured "mpds::codecs::CodecState::Configured"
        CppClosed "mpds::codecs::CodecState::Closed"

    cdef cppclass CppDataConfig "mpds::codecs::DataConfig":
        CppDataConfig() noexcept
        string codec_uri
        vector[uint8_t] codec_privdata

    cdef cppclass CppEncodedDataSample "mpds::codecs::EncodedDataSample":
        CppEncodedDataSample() noexcept
        cppoptional[CppDataConfig] config
        cppoptional[CppPacket] packet

    cdef cppclass CppDataSample "mpds::codecs::DataSample":
        CppDataSample() noexcept
        CppFraction timestamp
        cppoptional[CppFraction] duration


cdef extern from "codecs/data_python/adapter.hpp" namespace "mpds::python":
    void set_python_data_sample_value(CppDataSample&, PyObject*) except +
    PyObject* get_python_data_sample_value(const CppDataSample&) except +


class CodecState(IntEnum):
    Unconfigured = CppUnconfigured
    Configured = CppConfigured
    Closed = CppClosed


class PacketType(IntEnum):
    Key = CppPacketKey
    Delta = CppPacketDelta


cdef class DataConfig:
    cdef CppDataConfig _value

    def __cinit__(self):
        self._value = CppDataConfig()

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
    cdef DataConfig _from_cpp(const CppDataConfig& native):
        cdef DataConfig result = DataConfig.__new__(DataConfig)
        result._value = native
        return result


cdef class Packet:
    cdef CppPacket _value

    def __cinit__(self):
        self._value = CppPacket()

    def __init__(self, bytes data, Fraction timestamp, duration=None,
                 type=PacketType.Key, decode_timestamp=None):
        cdef string raw = data
        self._value.data.assign(
            <const uint8_t*>raw.data(), <const uint8_t*>raw.data() + raw.size()
        )
        self._value.timestamp = timestamp._value
        self._value.type = <CppPacketType><int>type
        if duration is not None:
            if not isinstance(duration, Fraction):
                raise TypeError("duration must be Fraction or None")
            self._value.duration = (<Fraction>duration)._value
        if decode_timestamp is not None:
            if not isinstance(decode_timestamp, Fraction):
                raise TypeError("decode_timestamp must be Fraction or None")
            self._value.decode_timestamp = (<Fraction>decode_timestamp)._value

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
        return Fraction(self._value.timestamp.numerator(), self._value.timestamp.denominator())

    @timestamp.setter
    def timestamp(self, Fraction timestamp):
        self._value.timestamp = timestamp._value

    @property
    def duration(self):
        if not self._value.duration.has_value():
            return None
        cdef CppFraction t = self._value.duration.value()
        return Fraction(t.numerator(), t.denominator())

    @duration.setter
    def duration(self, duration):
        if duration is None:
            self._value.duration.reset()
        elif isinstance(duration, Fraction):
            self._value.duration = (<Fraction>duration)._value
        else:
            raise TypeError("duration must be Fraction or None")

    @property
    def type(self):
        return PacketType(self._value.type)

    @type.setter
    def type(self, type):
        self._value.type = <CppPacketType><int>PacketType(type)

    @property
    def decode_timestamp(self):
        if not self._value.decode_timestamp.has_value():
            return None
        cdef CppFraction t = self._value.decode_timestamp.value()
        return Fraction(t.numerator(), t.denominator())

    @decode_timestamp.setter
    def decode_timestamp(self, timestamp):
        if timestamp is None:
            self._value.decode_timestamp.reset()
        elif isinstance(timestamp, Fraction):
            self._value.decode_timestamp = (<Fraction>timestamp)._value
        else:
            raise TypeError("decode_timestamp must be Fraction or None")

    @staticmethod
    cdef Packet _from_cpp(const CppPacket& native):
        cdef Packet result = Packet.__new__(Packet)
        result._value = native
        return result


cdef class EncodedDataSample:
    cdef CppEncodedDataSample _value

    def __cinit__(self):
        self._value = CppEncodedDataSample()

    def __init__(self, config=None, packet=None):
        if config is not None:
            if not isinstance(config, DataConfig):
                raise TypeError("config must be DataConfig or None")
            self._value.config = (<DataConfig>config)._value
        if packet is not None:
            if not isinstance(packet, Packet):
                raise TypeError("packet must be Packet or None")
            self._value.packet = (<Packet>packet)._value

    @property
    def config(self):
        if not self._value.config.has_value():
            return None
        return DataConfig._from_cpp(self._value.config.value())

    @config.setter
    def config(self, config):
        if config is None:
            self._value.config.reset()
        elif isinstance(config, DataConfig):
            self._value.config = (<DataConfig>config)._value
        else:
            raise TypeError("config must be DataConfig or None")

    @property
    def packet(self):
        if not self._value.packet.has_value():
            return None
        return Packet._from_cpp(self._value.packet.value())

    @packet.setter
    def packet(self, packet):
        if packet is None:
            self._value.packet.reset()
        elif isinstance(packet, Packet):
            self._value.packet = (<Packet>packet)._value
        else:
            raise TypeError("packet must be Packet or None")

    def _native_capsule(self):
        return PyCapsule_New(<void*>&self._value, "mpds.EncodedDataSample", NULL)

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.EncodedDataSample")
        if ptr == NULL:
            raise ValueError("invalid native EncodedDataSample capsule")
        cdef EncodedDataSample result = EncodedDataSample.__new__(EncodedDataSample)
        result._value = (<CppEncodedDataSample*>ptr)[0]
        return result


cdef class DataSample:
    cdef CppDataSample _value

    def __cinit__(self):
        self._value = CppDataSample()

    def __init__(self, value, Fraction timestamp, duration=None):
        set_python_data_sample_value(self._value, <PyObject*>value)
        self._value.timestamp = timestamp._value
        if duration is not None:
            if not isinstance(duration, Fraction):
                raise TypeError("duration must be Fraction or None")
            self._value.duration = (<Fraction>duration)._value

    @property
    def value(self):
        cdef PyObject* value = get_python_data_sample_value(self._value)
        try:
            return <object>value
        finally:
            Py_DECREF(<object>value)

    @value.setter
    def value(self, value):
        set_python_data_sample_value(self._value, <PyObject*>value)

    @property
    def timestamp(self):
        return Fraction(self._value.timestamp.numerator(), self._value.timestamp.denominator())

    @timestamp.setter
    def timestamp(self, Fraction timestamp):
        self._value.timestamp = timestamp._value

    @property
    def duration(self):
        if not self._value.duration.has_value():
            return None
        cdef CppFraction t = self._value.duration.value()
        return Fraction(t.numerator(), t.denominator())

    @duration.setter
    def duration(self, duration):
        if duration is None:
            self._value.duration.reset()
        elif isinstance(duration, Fraction):
            self._value.duration = (<Fraction>duration)._value
        else:
            raise TypeError("duration must be Fraction or None")

    def _native_capsule(self):
        return PyCapsule_New(<void*>&self._value, "mpds.DataSample", NULL)

    @staticmethod
    def _from_native_capsule(capsule):
        cdef void* ptr = PyCapsule_GetPointer(capsule, "mpds.DataSample")
        if ptr == NULL:
            raise ValueError("invalid native DataSample capsule")
        cdef DataSample result = DataSample.__new__(DataSample)
        result._value = (<CppDataSample*>ptr)[0]
        return result
