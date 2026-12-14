// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/errors.hpp"
#include <Python.h>

namespace mpds::python {

// Set the Python exception for MPDS-specific errors, then let Cython
// perform its normal translation for all other C++ exceptions.
inline void rethrow_exception() {
    try {
        throw;
    } catch (const UnsupportedError& error) {
        if (!PyErr_Occurred()) {
            if (auto* module = PyImport_ImportModule("mpds_generic.errors")) {
                auto* type = PyObject_GetAttrString(module, "UnsupportedError");
                Py_DECREF(module);
                if (type) {
                    PyErr_SetString(type, error.what());
                    Py_DECREF(type);
                }
            }
        }
        throw;
    }
}

} // namespace mpds::python
