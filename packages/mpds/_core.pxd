# Native declarations shared by the Cython API modules.
from cpython.ref cimport PyObject
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libcpp.map cimport map as cppmap
from libcpp.memory cimport unique_ptr, shared_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.utility cimport pair
from libcpp.vector cimport vector


cdef extern from "dlpack/dlpack.h":
    ctypedef enum DLDeviceType:
        kDLCPU
        kDLCUDA

    ctypedef struct DLDevice:
        int device_type
        int device_id

    ctypedef struct DLDataType:
        uint8_t code
        uint8_t bits
        uint16_t lanes

    ctypedef struct DLTensor:
        void* data
        DLDevice device
        int ndim
        DLDataType dtype
        int64_t* shape
        int64_t* strides
        uint64_t byte_offset

    ctypedef struct DLManagedTensor:
        void (*deleter)(DLManagedTensor*)

    ctypedef struct DLManagedTensorVersioned:
        void (*deleter)(DLManagedTensorVersioned*)


cdef extern from "mpds/datatypes/common.hpp" namespace "mpds":
    cdef enum DataType "mpds::DataType":
        BoolType "mpds::DataType::Bool"
        Int8Type "mpds::DataType::Int8"
        Int16Type "mpds::DataType::Int16"
        Int32Type "mpds::DataType::Int32"
        Int64Type "mpds::DataType::Int64"
        UInt8Type "mpds::DataType::UInt8"
        UInt16Type "mpds::DataType::UInt16"
        UInt32Type "mpds::DataType::UInt32"
        UInt64Type "mpds::DataType::UInt64"
        Float32Type "mpds::DataType::Float32"
        Float64Type "mpds::DataType::Float64"
        FractionType "mpds::DataType::Fraction"
        StringType "mpds::DataType::String"
        BytesType "mpds::DataType::Bytes"
        ObjectType "mpds::DataType::Object"
        TensorType "mpds::DataType::Tensor"
        ImageType "mpds::DataType::Image"


cdef extern from "<span>" namespace "std":
    cdef cppclass TensorShape "std::span<const std::int64_t>":
        size_t size() const
        const int64_t& operator[](size_t) const


cdef extern from "mpds/datatypes/tensor.hpp" namespace "mpds":
    cdef cppclass Tensor "mpds::Tensor":
        @staticmethod
        const Tensor& cast(const Tensor&)
        @staticmethod
        shared_ptr[const Tensor] cast(const Image&) except +
        @staticmethod
        shared_ptr[const Tensor] cast(shared_ptr[const Image]) except +
        DLManagedTensorVersioned* to_dlpack() except +
        shared_ptr[const Tensor] to_cpu() except +
        TensorShape shape() const
        DLDataType dtype() const
        const DLTensor& view() const


ctypedef const Tensor ConstTensor


cdef extern from "mpds/datatypes/image.hpp" namespace "mpds":
    cdef enum ImageFormat "mpds::ImageFormat":
        Gray "mpds::ImageFormat::GRAY8"
        Rgb "mpds::ImageFormat::RGB24"
        Yuv "mpds::ImageFormat::YUV420P"
        Nv12 "mpds::ImageFormat::NV12"

    cdef cppclass Image "mpds::Image":
        @staticmethod
        shared_ptr[const Image] cast(shared_ptr[const Image]) except +
        @staticmethod
        const Image& cast(const Image&)
        @staticmethod
        shared_ptr[const Image] cast(const Tensor&) except +
        @staticmethod
        shared_ptr[const Image] cast(shared_ptr[const Tensor]) except +
        unsigned int width() const
        unsigned int height() const
        ImageFormat format() const
        shared_ptr[const Tensor] tensor() except +

    cdef cppclass TensorImage "mpds::TensorImage"(Image):
        TensorImage(const Tensor&) except +
        TensorImage(const Tensor&, ImageFormat) except +
        TensorImage(shared_ptr[const Tensor]) except +
        TensorImage(shared_ptr[const Tensor], ImageFormat) except +


ctypedef const Image ConstImage


cdef extern from "mpds/utils/fraction.hpp" namespace "mpds::utils":
    cdef cppclass Fraction "mpds::utils::Fraction":
        Fraction() noexcept
        Fraction(int64_t numerator, int64_t denominator) noexcept
        int64_t numerator() const
        int64_t denominator() const


cdef extern from "mpds/dataset/spec.hpp" namespace "mpds":
    cdef cppclass DatasetVersion "mpds::DatasetVersion":
        DatasetVersion() noexcept
        unsigned int major
        unsigned int minor
        unsigned int patch
        @staticmethod
        DatasetVersion parse(const string& text) except +
        string to_string() const

    cdef cppclass DatasetSpec "mpds::DatasetSpec":
        DatasetSpec() noexcept
        DatasetVersion version
        @staticmethod
        DatasetSpec parse(const string& text) except +
        string serialize() except +
        DatasetSpec normalize_v2() except +


cdef extern from "mpds/dataset/codec_registry.hpp" namespace "mpds":
    cdef cppclass DatasetCodecRegistry "mpds::DatasetCodecRegistry":
        DatasetCodecRegistry(bint register_builtins) except +
        void register_default_encoder(DataType dtype, string selector) except +
        void register_default_decoder(DataType dtype, string selector) except +


cdef extern from "mpds/codecs/data_arraycodec.hpp" namespace "mpds::codecs":
    void register_data_arraycodec(DatasetCodecRegistry&) except +

cdef extern from "mpds/codecs/av_gstreamer.hpp" namespace "mpds::codecs":
    void register_av_gstreamer(DatasetCodecRegistry&) except +


cdef extern from "<filesystem>" namespace "std::filesystem":
    cdef cppclass Path "std::filesystem::path":
        Path(const string& path) except + nogil


cdef extern from "mpds/utils/task.hpp" namespace "mpds::utils":
    cdef cppclass Task[T]:
        T get() except + nogil


cdef extern from "mpds/device.hpp" namespace "mpds":
    cdef enum DeviceType "mpds::DeviceType":
        CPU "mpds::DeviceType::CPU"
        CUDA "mpds::DeviceType::CUDA"
        WebGPU "mpds::DeviceType::WebGPU"
        Auto "mpds::DeviceType::Auto"

    cdef cppclass Device "mpds::Device":
        Device() noexcept
        DeviceType type
        int index


cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass Value "mpds::Value":
        Value() except +
        Value(const shared_ptr[const Tensor]&) except +
        Value(const shared_ptr[const Image]&) except +

    cdef cppclass Row "mpds::Row":
        Row() except +
        Value& operator[](const string&)
        const Value& at(const string&) except +

    cdef cppclass ColumnCreateOptions "mpds::ColumnCreateOptions":
        ColumnCreateOptions() noexcept
        optional[string] encoder
        cppmap[string, string] encoder_options
        optional[Device] device
        optional[Fraction] time_base

    cdef cppclass ColumnOpenOptions "mpds::ColumnOpenOptions":
        ColumnOpenOptions() noexcept
        optional[string] decoder
        cppmap[string, string] decoder_options
        optional[Device] device

    cdef cppclass CreateOptions "mpds::CreateOptions":
        CreateOptions() noexcept
        DatasetSpec spec
        cppmap[string, ColumnCreateOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[Device] default_device

    cdef cppclass OpenOptions "mpds::OpenOptions":
        OpenOptions() noexcept nogil
        cppmap[string, ColumnOpenOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[Device] default_device

    cdef enum ReadMode "mpds::ReadMode":
        Exact "mpds::ReadMode::Exact"
        Previous "mpds::ReadMode::Previous"

    cdef cppclass DatasetSample "mpds::DatasetSample":
        DatasetSample() except +
        Fraction timestamp
        string key
        Value value

    cdef cppclass DatasetIterator "mpds::Dataset::AsyncIterator":
        DatasetIterator(const DatasetIterator&) except + nogil
        Task[optional[DatasetSample]] next() except + nogil

    cdef cppclass Dataset "mpds::Dataset":
        const DatasetSpec& spec() const
        cppmap[string, size_t] count(optional[Fraction] begin, optional[Fraction] end,
                                    bint include_begin, bint include_end,
                                    optional[vector[string]] columns) except + nogil
        cppmap[string, pair[Fraction, Fraction]] get_coord_range(
            optional[Fraction] begin, optional[Fraction] end,
            bint include_begin, bint include_end,
            optional[vector[string]] columns) except + nogil
        @staticmethod
        Task[unique_ptr[Dataset]] create(const Path& path,
                                            CreateOptions options) except + nogil
        @staticmethod
        Task[unique_ptr[Dataset]] open(const Path& path,
                                          OpenOptions options) except + nogil
        Task[void] write(Fraction timestamp, Row values) except + nogil
        Task[Row] read(Fraction timestamp, optional[vector[string]] columns,
                       ReadMode mode) except + nogil
        Task[vector[Row]] read_batch(vector[Fraction] timestamps,
                                    optional[vector[string]] columns,
                                    ReadMode mode) except + nogil
        DatasetIterator read_range(optional[Fraction] begin, optional[Fraction] end,
                                   optional[vector[string]] columns,
                                   bint include_begin, bint include_end) except + nogil
        Task[void] close() except + nogil

cdef extern from "mpds/container/common.hpp" namespace "mpds":
    cdef enum PacketType "mpds::PacketType":
        PacketKey "mpds::PacketType::Key"
        PacketDelta "mpds::PacketType::Delta"

    cdef cppclass Packet "mpds::Packet":
        Packet() noexcept
        vector[uint8_t] data
        Fraction timestamp
        optional[Fraction] duration
        PacketType type
        optional[Fraction] decode_timestamp
        optional[Fraction] decode_duration


cdef extern from "mpds/codecs/common.hpp" namespace "mpds::codecs":
    cdef enum CodecState "mpds::codecs::CodecState":
        CodecUnconfigured "mpds::codecs::CodecState::Unconfigured"
        CodecConfigured "mpds::codecs::CodecState::Configured"
        CodecClosed "mpds::codecs::CodecState::Closed"

    cdef cppclass DataConfig "mpds::codecs::DataConfig":
        DataConfig() noexcept
        string codec_uri
        vector[uint8_t] codec_privdata

    cdef cppclass EncodedDataSample "mpds::codecs::EncodedDataSample":
        EncodedDataSample() noexcept
        optional[DataConfig] config
        optional[Packet] packet

    cdef cppclass DataSample "mpds::codecs::DataSample":
        DataSample() noexcept
        Value value
        Fraction timestamp
        optional[Fraction] duration

cdef extern from "_bindings/python.hpp" namespace "mpds::python":
    DLManagedTensor* export_legacy_dlpack(const Tensor&) except +
    shared_ptr[const Tensor] adopt_legacy_dlpack(DLManagedTensor*) except +
    shared_ptr[const Tensor] adopt_dlpack(DLManagedTensorVersioned*) except +
    vector[string] row_keys(const Row&) except +
    optional[DataType] column_type(const DatasetSpec&, const string&) except +
    Value python_value(PyObject*) except +
    object to_python_value(const Value&) except +
