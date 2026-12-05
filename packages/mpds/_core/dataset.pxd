# SPDX-License-Identifier: Apache-2.0
from cpython.pycapsule cimport PyCapsule_GetPointer
# Native declarations shared by the Cython API modules.
from cpython.ref cimport PyObject
from libc.stddef cimport size_t
from libcpp.map cimport map as cppmap
from libcpp.memory cimport unique_ptr, shared_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
from libcpp.utility cimport pair
from libcpp.vector cimport vector


from mpds._core.datatypes.tensor cimport Tensor
from mpds._core.datatypes.image cimport Image
from mpds._core.device cimport DeviceSpec
from mpds._core.utils.fraction cimport Fraction

cdef extern from "mpds/datatypes/common.hpp" namespace "mpds":
    cdef enum DataType "mpds::DataType":
        DataType_Bool "mpds::DataType::Bool"
        DataType_Int8 "mpds::DataType::Int8"
        DataType_Int16 "mpds::DataType::Int16"
        DataType_Int32 "mpds::DataType::Int32"
        DataType_Int64 "mpds::DataType::Int64"
        DataType_UInt8 "mpds::DataType::UInt8"
        DataType_UInt16 "mpds::DataType::UInt16"
        DataType_UInt32 "mpds::DataType::UInt32"
        DataType_UInt64 "mpds::DataType::UInt64"
        DataType_Float32 "mpds::DataType::Float32"
        DataType_Float64 "mpds::DataType::Float64"
        DataType_Fraction "mpds::DataType::Fraction"
        DataType_String "mpds::DataType::String"
        DataType_Bytes "mpds::DataType::Bytes"
        DataType_Object "mpds::DataType::Object"
        DataType_Tensor "mpds::DataType::Tensor"
        DataType_Image "mpds::DataType::Image"

cdef extern from "mpds/dataset/codec_registry.hpp" namespace "mpds":
    cdef cppclass DatasetCodecRegistry "mpds::DatasetCodecRegistry":
        DatasetCodecRegistry(bint register_builtins) except +
        void register_default_encoder(DataType dtype, string selector) except +
        void register_default_decoder(DataType dtype, string selector) except +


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
        optional[DataType] column_type(const string&) except +

cdef extern from "<filesystem>" namespace "std::filesystem":
    cdef cppclass Path "std::filesystem::path":
        Path(const string& path) except + nogil


cdef extern from "mpds/utils/io.hpp" namespace "mpds::utils":
    cdef cppclass FileIO:
        pass

cdef extern from "_core/python_io.hpp" namespace "mpds::python":
    shared_ptr[FileIO] python_file_io(PyObject*) except +


cdef extern from "mpds/utils/task.hpp" namespace "mpds::utils":
    cdef cppclass Task[T]:
        T get() except + nogil

cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass Value "mpds::Value":
        Value() except +
        Value(const shared_ptr[const Tensor]&) except +
        Value(const shared_ptr[const Image]&) except +

ctypedef unordered_map[string, Value] Row

cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass ColumnCreateOptions "mpds::ColumnCreateOptions":
        ColumnCreateOptions() noexcept
        optional[string] encoder
        cppmap[string, string] encoder_options
        optional[DeviceSpec] device
        optional[Fraction] time_base

    cdef cppclass ColumnOpenOptions "mpds::ColumnOpenOptions":
        ColumnOpenOptions() noexcept
        optional[string] decoder
        cppmap[string, string] decoder_options
        optional[DeviceSpec] device

    cdef cppclass CreateOptions "mpds::CreateOptions":
        CreateOptions() noexcept
        DatasetSpec spec
        cppmap[string, ColumnCreateOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[DeviceSpec] device

    cdef cppclass OpenOptions "mpds::OpenOptions":
        OpenOptions() noexcept nogil
        cppmap[string, ColumnOpenOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[DeviceSpec] device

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
        Task[unique_ptr[Dataset]] create(shared_ptr[FileIO] file,
                                            CreateOptions options) except + nogil
        @staticmethod
        Task[unique_ptr[Dataset]] open(const Path& path,
                                          OpenOptions options) except + nogil
        @staticmethod
        Task[unique_ptr[Dataset]] open(shared_ptr[FileIO] file,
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

cdef extern from "_core/python.hpp" namespace "mpds::python":
    Value python_value(PyObject*) except +
    object to_python_value(const Value&) except +

cdef extern from "_core/python.hpp" namespace "mpds::python":
    object registry_capsule(const shared_ptr[DatasetCodecRegistry]&)

cdef inline shared_ptr[DatasetCodecRegistry] registry_from_capsule(object capsule):
    return (<shared_ptr[DatasetCodecRegistry]*>PyCapsule_GetPointer(capsule, "mpds.DatasetCodecRegistry"))[0]
