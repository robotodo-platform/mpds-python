# cython: language_level=3, cpp_locals=True, c_string_type=unicode, c_string_encoding=utf8

import json
from enum import IntEnum

from cpython.pycapsule cimport (
    PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New, PyCapsule_SetName,
)
from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.ref cimport PyObject, Py_DECREF
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint64_t
from libcpp.memory cimport unique_ptr, shared_ptr, make_shared
from libcpp.map cimport map as cppmap
from libcpp.string cimport string
from libcpp.vector cimport vector
from cython.operator cimport dereference as deref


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

    ctypedef struct DLManagedTensorVersioned:
        pass


cdef extern from "mpds/datatypes/tensor.hpp" namespace "mpds":
    cdef cppclass CppTensor "mpds::Tensor":
        CppTensor(const CppTensor&) except +
        DLManagedTensorVersioned* to_dlpack() except +
        CppTensor to_cpu() except +
        const DLTensor& view() const


cdef extern from "mpds/datatypes/image.hpp" namespace "mpds":
    cdef cppclass CppImage "mpds::Image":
        unsigned int width() const
        unsigned int height() const
        CppTensor tensor() except +

    cdef enum CppPixelFormat "mpds::PixelFormat":
        CppGray "mpds::PixelFormat::GRAY8"
        CppRgb "mpds::PixelFormat::RGB24"
        CppYuv "mpds::PixelFormat::YUV420P"
        CppNv12 "mpds::PixelFormat::NV12"


cdef extern from "mpds/utils/fraction.hpp" namespace "mpds::utils":
    cdef cppclass CppFraction "mpds::utils::Fraction":
        CppFraction() noexcept
        CppFraction(int64_t numerator, int64_t denominator) noexcept
        int64_t numerator() const
        int64_t denominator() const


cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass CppDatasetSpec "mpds::DatasetSpec":
        CppDatasetSpec() noexcept
        @staticmethod
        CppDatasetSpec parse(const string& text) except +
        string serialize() const


cdef extern from "mpds/dataset/codec_registry.hpp" namespace "mpds":
    cdef enum CppCodecCategory "mpds::CodecCategory":
        CppScalar "mpds::CodecCategory::Scalar"
        CppObject "mpds::CodecCategory::Object"
        CppTensorCategory "mpds::CodecCategory::Tensor"
        CppImageCategory "mpds::CodecCategory::Image"

    cdef cppclass CppRegistry "mpds::DatasetCodecRegistry":
        CppRegistry(bint register_json) except +
        void register_default_encoder(CppCodecCategory category, string selector) except +
        void register_default_decoder(CppCodecCategory category, string selector) except +


cdef extern from "<filesystem>" namespace "std::filesystem":
    cdef cppclass CppPath "std::filesystem::path":
        CppPath(const string& path) except + nogil


cdef extern from "mpds/utils/task.hpp" namespace "mpds::utils":
    cdef cppclass Task[T]:
        T get() except + nogil


cdef extern from "mpds/dataset.hpp" namespace "mpds":
    cdef cppclass CppRow "mpds::Row":
        CppRow() except +

    cdef cppclass CppColumnCreateOptions "mpds::ColumnCreateOptions":
        CppColumnCreateOptions() noexcept
        string encoder

    cdef cppclass CppColumnOpenOptions "mpds::ColumnOpenOptions":
        CppColumnOpenOptions() noexcept
        string decoder

    cdef cppclass CppCreateOptions "mpds::CreateOptions":
        CppCreateOptions() noexcept
        CppDatasetSpec spec
        cppmap[string, CppColumnCreateOptions] column_options
        shared_ptr[const CppRegistry] codec_registry

    cdef cppclass CppOpenOptions "mpds::OpenOptions":
        CppOpenOptions() noexcept nogil
        cppmap[string, CppColumnOpenOptions] column_options
        shared_ptr[const CppRegistry] codec_registry

    cdef cppclass CppDataset "mpds::Dataset":
        const CppDatasetSpec& spec() const
        @staticmethod
        Task[unique_ptr[CppDataset]] create(const CppPath& path,
                                            CppCreateOptions options) except + nogil
        @staticmethod
        Task[unique_ptr[CppDataset]] open(const CppPath& path,
                                          CppOpenOptions options) except + nogil
        Task[void] write(CppFraction timestamp, CppRow values) except + nogil
        Task[CppRow] read(CppFraction timestamp) except + nogil
        Task[void] close() except + nogil


cdef extern from "codecs/data_python/adapter.hpp" namespace "mpds::python":
    void put_python_value(CppRow&, const string&, PyObject*) except +
    bint is_python_value(const CppRow&, const string&) except +
    PyObject* get_python_value(const CppRow&, const string&) except +
    void native_register_encoder "mpds::python::register_encoder"(
        shared_ptr[CppRegistry], const string&, const vector[string]&, PyObject*) except +
    void native_register_decoder "mpds::python::register_decoder"(
        shared_ptr[CppRegistry], const string&, const vector[string]&, PyObject*) except +


# Native image conversion; Python data values use the opaque Python codec bridge.
cdef extern from *:
    """
    #include "mpds/dataset.hpp"
    #include <memory>
    #include <stdexcept>
    #include <string>
    #include <vector>

    inline std::shared_ptr<mpds::Image> mpds_cython_make_image(
        const mpds::Tensor& tensor, int format) {
        return std::make_shared<mpds::TensorImage>(
            tensor, static_cast<mpds::PixelFormat>(format));
    }
    inline int mpds_cython_image_format(const std::shared_ptr<mpds::Image>& image) {
        return static_cast<int>(image->pixel_format());
    }
    inline mpds::Tensor mpds_cython_image_tensor(const std::shared_ptr<mpds::Image>& image) {
        return image->tensor();
    }

    inline void mpds_cython_release_dlpack(DLManagedTensorVersioned* handle) {
        if (handle && handle->deleter)
            handle->deleter(handle);
    }
    // DLPack allocation owners may hold Python references, including NumPy
    // arrays. The final reference can be released on a native codec thread.
    struct MPDSPythonDLPackOwner {
        DLManagedTensorVersioned handle{};
        DLManagedTensorVersioned* source = nullptr;
    };
    inline mpds::Tensor mpds_cython_adopt_dlpack(DLManagedTensorVersioned* handle) {
        std::unique_ptr<MPDSPythonDLPackOwner> owner;
        bool transferred = false;
        try {
            owner = std::make_unique<MPDSPythonDLPackOwner>();
            owner->source = handle;
            owner->handle = *handle;
            owner->handle.manager_ctx = owner.get();
            owner->handle.deleter = [](DLManagedTensorVersioned* ptr) {
                std::unique_ptr<MPDSPythonDLPackOwner> released(
                    static_cast<MPDSPythonDLPackOwner*>(ptr->manager_ctx));
                const auto gil = PyGILState_Ensure();
                mpds_cython_release_dlpack(released->source);
                PyGILState_Release(gil);
            };
            auto* guarded = &owner.release()->handle;
            transferred = true;
            return mpds::Tensor::from_dlpack(guarded);
        } catch (...) {
            if (!transferred)
                mpds_cython_release_dlpack(handle);
            throw;
        }
    }

    inline void mpds_cython_add_image(mpds::Row& row, const std::string& name,
                                     const std::shared_ptr<mpds::Image>& image) {
        row.emplace(name, std::shared_ptr<const mpds::Image>(image));
    }
    inline void mpds_cython_add_tensor(mpds::Row& row, const std::string& name,
                                      const mpds::Tensor& tensor) {
        row.emplace(name, tensor);
    }
    inline std::vector<std::string> mpds_cython_row_keys(const mpds::Row& row) {
        std::vector<std::string> names;
        names.reserve(row.size());
        for (const auto& entry : row)
            names.push_back(entry.first);
        return names;
    }
    inline bool mpds_cython_is_image(const mpds::Row& row, const std::string& name) {
        return std::holds_alternative<std::shared_ptr<const mpds::Image>>(row.at(name));
    }
    inline bool mpds_cython_is_tensor(const mpds::Row& row, const std::string& name) {
        return std::holds_alternative<mpds::Tensor>(row.at(name));
    }
    inline mpds::Tensor mpds_cython_get_tensor(
        const mpds::Row& row, const std::string& name) {
        return std::get<mpds::Tensor>(row.at(name));
    }
    inline std::shared_ptr<mpds::Image> mpds_cython_get_image(
        const mpds::Row& row, const std::string& name) {
        return std::const_pointer_cast<mpds::Image>(
            std::get<std::shared_ptr<const mpds::Image>>(row.at(name)));
    }

    """
    shared_ptr[CppImage] _make_image "mpds_cython_make_image"(const CppTensor&, int) except +
    int _image_format "mpds_cython_image_format"(const shared_ptr[CppImage]&) except +
    CppTensor _image_tensor "mpds_cython_image_tensor"(const shared_ptr[CppImage]&) except +
    CppTensor _adopt_dlpack "mpds_cython_adopt_dlpack"(DLManagedTensorVersioned*) except +
    void _release_dlpack "mpds_cython_release_dlpack"(DLManagedTensorVersioned*)
    void _add_image "mpds_cython_add_image"(CppRow&, const string&, const shared_ptr[CppImage]&) except +
    void _add_tensor "mpds_cython_add_tensor"(CppRow&, const string&, const CppTensor&) except +
    vector[string] _row_keys "mpds_cython_row_keys"(const CppRow&) except +
    bint _is_image "mpds_cython_is_image"(const CppRow&, const string&) except +
    bint _is_tensor "mpds_cython_is_tensor"(const CppRow&, const string&) except +
    CppTensor _tensor "mpds_cython_get_tensor"(const CppRow&, const string&) except +
    shared_ptr[CppImage] _image "mpds_cython_get_image"(const CppRow&, const string&) except +


cdef void _dlpack_capsule_destructor(object capsule) noexcept:
    if PyCapsule_IsValid(capsule, "dltensor_versioned"):
        _release_dlpack(<DLManagedTensorVersioned*>PyCapsule_GetPointer(
            capsule, "dltensor_versioned"))


class PixelFormat(IntEnum):
    GRAY8 = CppGray
    RGB24 = CppRgb
    YUV420P = CppYuv
    NV12 = CppNv12
    L = GRAY8
    RGB = RGB24


cdef class Tensor:
    cdef CppTensor* _value

    def __cinit__(self):
        self._value = NULL

    def __init__(self, source):
        cdef object capsule
        cdef DLManagedTensorVersioned* handle
        if isinstance(source, Tensor):
            self._value = new CppTensor(deref((<Tensor>source)._value))
            return
        if not hasattr(source, "__dlpack__") or not hasattr(source, "__dlpack_device__"):
            raise TypeError("Tensor requires the DLPack array protocol")
        device_type, device_index = source.__dlpack_device__()
        if device_type == kDLCUDA:
            raise NotImplementedError("CUDA tensor import needs a stream-aware native bridge")
        if device_type != kDLCPU:
            raise ValueError("unsupported tensor device")
        capsule = source.__dlpack__(max_version=(1, 0))
        if not PyCapsule_IsValid(capsule, "dltensor_versioned"):
            raise TypeError("DLPack producer must support versioned capsules")
        handle = <DLManagedTensorVersioned*>PyCapsule_GetPointer(
            capsule, "dltensor_versioned")
        PyCapsule_SetName(capsule, "used_dltensor_versioned")
        self._value = new CppTensor(_adopt_dlpack(handle))

    def __dealloc__(self):
        del self._value

    @staticmethod
    cdef Tensor _from_cpp(const CppTensor& value):
        cdef Tensor tensor = Tensor.__new__(Tensor)
        tensor._value = new CppTensor(value)
        return tensor

    @property
    def shape(self):
        cdef const DLTensor* view = &self._value.view()
        return tuple(view.shape[i] for i in range(view.ndim))

    @property
    def strides(self):
        cdef const DLTensor* view = &self._value.view()
        if view.strides != NULL:
            return tuple(view.strides[i] for i in range(view.ndim))
        stride = 1
        result = [0] * view.ndim
        for i in range(view.ndim - 1, -1, -1):
            result[i] = stride
            stride *= view.shape[i]
        return tuple(result)

    @property
    def device(self):
        return self.__dlpack_device__()

    def __dlpack_device__(self):
        cdef const DLTensor* view = &self._value.view()
        return (view.device.device_type, view.device.device_id)

    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        cdef DLManagedTensorVersioned* handle
        if max_version is not None and tuple(max_version) < (1, 0):
            raise BufferError("DLPack 1.0 is required")
        if copy is True:
            raise BufferError("DLPack copying is not supported")
        if dl_device is not None and tuple(dl_device) != self.device:
            raise BufferError("DLPack device transfer is not supported")
        if stream is not None:
            raise ValueError("a consumer stream requires CUDA synchronization")
        if self.device[0] == kDLCUDA:
            raise NotImplementedError("CUDA DLPack export needs a stream-aware native bridge")
        handle = self._value.to_dlpack()
        try:
            return PyCapsule_New(handle, "dltensor_versioned", _dlpack_capsule_destructor)
        except:
            _release_dlpack(handle)
            raise

    def to_cpu(self):
        return Tensor._from_cpp(self._value.to_cpu())

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        if copy is False and self.device[0] != kDLCPU:
            raise ValueError("copy=False requires CPU tensor storage")
        source = self if self.device[0] == kDLCPU else self.to_cpu()
        result = np.from_dlpack(source)
        if dtype is not None and np.dtype(dtype) != result.dtype:
            if copy is False:
                raise ValueError("copy=False cannot change tensor dtype")
            return result.astype(dtype)
        if copy is True:
            return result.copy()
        return result


cdef class Image:
    cdef shared_ptr[CppImage] _value

    def __init__(self):
        if type(self) is Image:
            raise TypeError("Image is abstract; construct TensorImage instead")

    @staticmethod
    cdef Image _from_cpp(shared_ptr[CppImage] source):
        cdef Image image = Image.__new__(Image)
        image._value = source
        return image

    @property
    def width(self):
        return self._value.get().width()

    @property
    def height(self):
        return self._value.get().height()

    @property
    def pixel_format(self):
        return PixelFormat(_image_format(self._value))

    def tensor(self):
        return Tensor._from_cpp(_image_tensor(self._value))

    def __array__(self, dtype=None, copy=None):
        return self.tensor().__array__(dtype=dtype, copy=copy)


cdef class TensorImage(Image):
    def __init__(self, source, pixel_format):
        cdef Tensor tensor = source if isinstance(source, Tensor) else Tensor(source)
        self._value = _make_image(deref(tensor._value), int(pixel_format))


cdef class Fraction:
    cdef CppFraction _value

    def __cinit__(self, int64_t numerator, int64_t denominator=1):
        self._value = CppFraction(numerator, denominator)

    @property
    def numerator(self):
        return self._value.numerator()

    @property
    def denominator(self):
        return self._value.denominator()


include "../codecs/_types.pxi"


cdef class DatasetSpec:
    cdef CppDatasetSpec _spec

    def __cinit__(self, schema):
        if not isinstance(schema, dict):
            raise TypeError("DatasetSpec expects an MPDS schema dictionary")
        self._spec = CppDatasetSpec.parse(json.dumps(schema, separators=(",", ":")))

    def serialize(self):
        return self._spec.serialize()


class CodecCategory(IntEnum):
    Scalar = CppScalar
    Object = CppObject
    Tensor = CppTensorCategory
    Image = CppImageCategory


cdef class _NativeDatasetCodecRegistry:
    cdef shared_ptr[CppRegistry] _registry

    def __cinit__(self):
        self._registry = make_shared[CppRegistry](False)

    def register_encoder(self, str name, codec, codecs):
        native_register_encoder(self._registry, name, codecs, <PyObject*>codec)

    def register_decoder(self, str name, codec, codecs):
        native_register_decoder(self._registry, name, codecs, <PyObject*>codec)

    def register_default_encoder(self, category, str selector):
        self._registry.get().register_default_encoder(
            <CppCodecCategory><int>CodecCategory(category), selector)

    def register_default_decoder(self, category, str selector):
        self._registry.get().register_default_decoder(
            <CppCodecCategory><int>CodecCategory(category), selector)

cdef object _take_python_value(const CppRow& row, const string& name):
    cdef PyObject* value = get_python_value(row, name)
    try:
        return <object>value
    finally:
        Py_DECREF(<object>value)


cdef class Dataset:
    cdef unique_ptr[CppDataset] _dataset
    cdef bint _closed
    cdef object _codecs

    def __cinit__(self):
        self._dataset = unique_ptr[CppDataset]()
        self._closed = False

    def __dealloc__(self):
        if self._dataset.get() != NULL:
            if not self._closed:
                try:
                    self._dataset.get().close().get()
                except:
                    pass

    @staticmethod
    def create(str path, DatasetSpec spec, *, codecs=None, encoders=None):
        from mpds.dataset.codec_registry import DatasetCodecRegistry
        cdef _NativeDatasetCodecRegistry native_registry
        cdef CppPath native_path = CppPath(path)
        cdef CppCreateOptions options = CppCreateOptions()
        cdef CppColumnCreateOptions column_option
        cdef unique_ptr[CppDataset] native_dataset
        if codecs is None:
            codecs = DatasetCodecRegistry()
        if not isinstance(codecs, DatasetCodecRegistry):
            raise TypeError("codecs must be a DatasetCodecRegistry")
        native_registry = codecs._native
        options.spec = spec._spec
        options.codec_registry = native_registry._registry
        for name, selector in (encoders or {}).items():
            column_option = CppColumnCreateOptions()
            column_option.encoder = selector
            options.column_options[name] = column_option
        with nogil:
            native_dataset = CppDataset.create(native_path, options).get()

        cdef Dataset result = Dataset.__new__(Dataset)
        result._dataset.reset(native_dataset.release())
        result._codecs = codecs
        return result

    @staticmethod
    def open(str path, *, codecs=None, decoders=None):
        from mpds.dataset.codec_registry import DatasetCodecRegistry
        cdef _NativeDatasetCodecRegistry native_registry
        cdef CppPath native_path = CppPath(path)
        cdef unique_ptr[CppDataset] native_dataset
        cdef CppOpenOptions options = CppOpenOptions()
        cdef CppColumnOpenOptions column_option
        if codecs is None:
            codecs = DatasetCodecRegistry()
        if not isinstance(codecs, DatasetCodecRegistry):
            raise TypeError("codecs must be a DatasetCodecRegistry")
        native_registry = codecs._native
        options.codec_registry = native_registry._registry
        for name, selector in (decoders or {}).items():
            column_option = CppColumnOpenOptions()
            column_option.decoder = selector
            options.column_options[name] = column_option
        with nogil:
            native_dataset = CppDataset.open(native_path, options).get()

        cdef Dataset result = Dataset.__new__(Dataset)
        result._dataset.reset(native_dataset.release())
        result._codecs = codecs
        return result

    def write(self, Fraction timestamp, dict values):
        cdef CppRow row = CppRow()
        for key, value in values.items():
            if isinstance(value, Image):
                _add_image(row, key, (<Image>value)._value)
            elif isinstance(value, Tensor):
                _add_tensor(row, key, deref((<Tensor>value)._value))
            else:
                put_python_value(row, key, <PyObject*>value)
        with nogil:
            self._dataset.get().write(timestamp._value, row).get()

    def read(self, Fraction timestamp):
        cdef CppRow row
        cdef dict result = {}
        with nogil:
            row = self._dataset.get().read(timestamp._value).get()
        for name in _row_keys(row):
            if is_python_value(row, name):
                result[name] = _take_python_value(row, name)
            elif _is_image(row, name):
                result[name] = Image._from_cpp(_image(row, name))
            elif _is_tensor(row, name):
                result[name] = Tensor._from_cpp(_tensor(row, name))
            else:
                raise TypeError("value is not supported by the registered Python codec")
        return result

    def close(self):
        if not self._closed:
            with nogil:
                self._dataset.get().close().get()
            self._closed = True
