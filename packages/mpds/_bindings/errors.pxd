# SPDX-License-Identifier: Apache-2.0

cdef extern from "_bindings/errors.hpp" namespace "mpds::python":
    void rethrow_exception() except +

cdef inline void translate_exception() except *:
    rethrow_exception()
