# SPDX-License-Identifier: Apache-2.0
from mpds._bindings.errors cimport translate_exception
from libc.stdint cimport int64_t

cdef extern from "mpds/utils/fraction.hpp" namespace "mpds::utils":
    cdef cppclass Fraction "mpds::utils::Fraction":
        Fraction() noexcept
        Fraction(int64_t numerator, int64_t denominator) noexcept
        int64_t numerator() except +translate_exception
        int64_t denominator() except +translate_exception

cdef inline Fraction fraction(object value) except *:
    from fractions import Fraction as PythonFraction

    if not isinstance(value, PythonFraction):
        raise TypeError("expected fractions.Fraction")
    return Fraction(value.numerator, value.denominator)


cdef inline object python_fraction(const Fraction& value):
    from fractions import Fraction as PythonFraction

    return PythonFraction(value.numerator(), value.denominator())
