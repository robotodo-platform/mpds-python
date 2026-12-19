# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception
from cpython.pycapsule cimport PyCapsule_GetPointer
# Native declarations shared by the Cython API modules.
from cpython.ref cimport PyObject
from libc.stddef cimport size_t
from libcpp.map cimport map as cppmap
from libcpp.memory cimport unique_ptr, shared_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector


from mpds._bindings.datatypes.tensor cimport Tensor
from mpds._bindings.datatypes.image cimport Image
from mpds._bindings.device cimport DeviceSpec
from mpds._bindings.utils.fraction cimport Fraction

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
        DatasetCodecRegistry(bint register_builtins) except +translate_exception
        void register_default_encoder(DataType dtype, string selector) except +translate_exception
        void register_default_decoder(DataType dtype, string selector) except +translate_exception


cdef extern from "mpds/datatypes/object.hpp" namespace "mpds":
    cdef cppclass Object "mpds::Object":
        Object() except +translate_exception
        @staticmethod
        Object parse(const string& text) except +translate_exception
        string dump() except +translate_exception

cdef extern from "mpds/dataset/spec.hpp" namespace "mpds":
    cdef cppclass DatasetSpec "mpds::DatasetSpec":
        DatasetSpec() noexcept
        optional[Object] raw_fields
        @staticmethod
        DatasetSpec parse(const Object&) except +translate_exception
        Object serialize() except +translate_exception
        optional[DataType] column_type(const string&) except +translate_exception

cdef extern from "<filesystem>" namespace "std::filesystem":
    cdef cppclass Path "std::filesystem::path":
        Path(const string& path) except +translate_exception nogil


cdef extern from "mpds/utils/io.hpp" namespace "mpds::utils":
    cdef cppclass FileIO:
        pass

cdef extern from "_bindings/python_io.hpp" namespace "mpds::python":
    shared_ptr[FileIO] python_file_io(PyObject*) except +translate_exception


cdef extern from "mpds/utils/task.hpp" namespace "mpds::utils":
    cdef cppclass Task[T]:
        T get() except +translate_exception nogil

cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass Value "mpds::Value":
        Value() except +translate_exception
        Value(const shared_ptr[const Tensor]&) except +translate_exception
        Value(const shared_ptr[const Image]&) except +translate_exception

ctypedef unordered_map[string, Value] Row

cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass ColumnCreateOptions "mpds::ColumnCreateOptions":
        ColumnCreateOptions() noexcept
        optional[string] encoder
        cppmap[string, string] encoder_options
        optional[DeviceSpec] device
        optional[Fraction] time_base
        bint time_rounding

    cdef cppclass ColumnOpenOptions "mpds::ColumnOpenOptions":
        ColumnOpenOptions() noexcept
        optional[string] decoder
        cppmap[string, string] decoder_options
        optional[DeviceSpec] device

    cdef cppclass CreateOptions "mpds::CreateOptions":
        CreateOptions() except +translate_exception
        DatasetSpec spec
        optional[Object] userdata
        cppmap[string, ColumnCreateOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[DeviceSpec] device

    cdef cppclass OpenOptions "mpds::OpenOptions":
        OpenOptions() noexcept nogil
        cppmap[string, ColumnOpenOptions] column_options
        shared_ptr[const DatasetCodecRegistry] codec_registry
        optional[DeviceSpec] device

    cdef cppclass Selection "mpds::Selection":
        Selection() except +translate_exception

    cdef cppclass SampleCoord "mpds::SampleCoord":
        Fraction coord
        string key

    cdef cppclass DatasetSample "mpds::DatasetSample":
        DatasetSample() except +translate_exception
        Fraction coord
        string key
        Value value

    cdef cppclass DatasetIterator "mpds::Dataset::SampleIterator":
        Task[optional[DatasetSample]] next() except +translate_exception nogil

    cdef cppclass CoordIterator "mpds::Dataset::CoordIterator":
        CoordIterator(const CoordIterator&) except +translate_exception nogil
        Task[optional[SampleCoord]] next() except +translate_exception nogil

    cdef cppclass Dataset "mpds::Dataset":
        const DatasetSpec& spec() const
        optional[Object] userdata() except +translate_exception nogil
        void set_userdata(optional[Object] value) except +translate_exception nogil
        @staticmethod
        Task[unique_ptr[Dataset]] create(const Path& path,
                                            CreateOptions options) except +translate_exception nogil
        @staticmethod
        Task[unique_ptr[Dataset]] create(shared_ptr[FileIO] file,
                                            CreateOptions options) except +translate_exception nogil
        @staticmethod
        Task[unique_ptr[Dataset]] open(const Path& path,
                                          OpenOptions options) except +translate_exception nogil
        @staticmethod
        Task[unique_ptr[Dataset]] open(shared_ptr[FileIO] file,
                                          OpenOptions options) except +translate_exception nogil
        Task[void] write_sample(DatasetSample sample) except +translate_exception nogil
        Task[void] write_sample(optional[Fraction] coord, string key, Value value) except +translate_exception nogil
        DatasetIterator read_samples(Selection selection, bint group_coord) except +translate_exception nogil
        CoordIterator read_coords(Selection selection) except +translate_exception nogil
        cppmap[string, size_t] count(Selection selection) except +translate_exception nogil
        cppmap[string, Fraction] min_coord(Selection selection) except +translate_exception nogil
        cppmap[string, Fraction] max_coord(Selection selection) except +translate_exception nogil
        Task[void] close() except +translate_exception nogil

cdef extern from "_bindings/python.hpp" namespace "mpds::python":
    Object spec_to_object(const DatasetSpec&) except +translate_exception
    Selection interval_selection(optional[Fraction] begin, optional[Fraction] end,
                                 bint include_begin, bint include_end,
                                 optional[vector[string]] keys) except +translate_exception
    Selection discrete_selection(vector[Fraction] coords,
                                 optional[vector[string]] keys) except +translate_exception
    Value python_value(PyObject*) except +translate_exception
    object to_python_value(const Value&) except +translate_exception

cdef extern from "_bindings/python.hpp" namespace "mpds::python":
    object registry_capsule(const shared_ptr[DatasetCodecRegistry]&)

cdef inline shared_ptr[DatasetCodecRegistry] registry_from_capsule(object capsule):
    return (<shared_ptr[DatasetCodecRegistry]*>PyCapsule_GetPointer(capsule, "mpds.DatasetCodecRegistry"))[0]
