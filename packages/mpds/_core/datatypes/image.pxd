# SPDX-License-Identifier: Apache-2.0
from cpython.pycapsule cimport PyCapsule_GetPointer
# Native declarations shared by the Cython API modules.
from libcpp.memory cimport shared_ptr


from mpds._core.datatypes.tensor cimport Tensor

cdef extern from "mpds/datatypes/image.hpp" namespace "mpds":
    cdef enum ImageFormat "mpds::ImageFormat":
        ImageFormat_GRAY8 "mpds::ImageFormat::GRAY8"
        ImageFormat_RGB24 "mpds::ImageFormat::RGB24"
        ImageFormat_YUV420P "mpds::ImageFormat::YUV420P"
        ImageFormat_NV12 "mpds::ImageFormat::NV12"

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

cdef extern from "_core/python.hpp" namespace "mpds::python":
    object image_capsule(const shared_ptr[ConstImage]&)

cdef inline shared_ptr[ConstImage] image_from_capsule(object capsule):
    return (<shared_ptr[ConstImage]*>PyCapsule_GetPointer(capsule, "mpds.Image"))[0]
