# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception
from cpython.pycapsule cimport PyCapsule_GetPointer
# Native declarations shared by the Cython API modules.
from libcpp.memory cimport shared_ptr
from libcpp.optional cimport optional


from mpds._bindings.datatypes.tensor cimport Tensor, Buffer

cdef extern from "mpds/datatypes/image.hpp" namespace "mpds":
    cdef enum ImageFormat "mpds::ImageFormat":
        ImageFormat_GRAY8 "mpds::ImageFormat::GRAY8"
        ImageFormat_RGB24 "mpds::ImageFormat::RGB24"
        ImageFormat_YUV420P "mpds::ImageFormat::YUV420P"
        ImageFormat_NV12 "mpds::ImageFormat::NV12"

    cdef cppclass Image "mpds::Image":
        @staticmethod
        shared_ptr[const Image] from_tensor(shared_ptr[const Tensor], optional[ImageFormat]) except +translate_exception
        @staticmethod
        shared_ptr[const Image] from_buffer(Buffer, unsigned int, unsigned int, ImageFormat) except +translate_exception
        unsigned int width() const
        unsigned int height() const
        ImageFormat format() const
        shared_ptr[const Tensor] to_tensor() except +translate_exception
        Buffer to_buffer() except +translate_exception

    cdef cppclass TensorImage "mpds::TensorImage"(Image):
        TensorImage(const Tensor&) except +translate_exception
        TensorImage(const Tensor&, ImageFormat) except +translate_exception
        TensorImage(shared_ptr[const Tensor]) except +translate_exception
        TensorImage(shared_ptr[const Tensor], ImageFormat) except +translate_exception


ctypedef const Image ConstImage

cdef extern from "_bindings/python.hpp" namespace "mpds::python":
    object image_capsule(const shared_ptr[ConstImage]&)

cdef inline shared_ptr[ConstImage] image_from_capsule(object capsule):
    return (<shared_ptr[ConstImage]*>PyCapsule_GetPointer(capsule, "mpds.Image"))[0]
