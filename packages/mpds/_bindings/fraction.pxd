from mpds cimport _core as core


cdef inline core.Fraction _fraction(object value) except *:
    from fractions import Fraction as _PythonFraction

    if not isinstance(value, _PythonFraction):
        raise TypeError("expected fractions.Fraction")
    return core.Fraction(value.numerator, value.denominator)


cdef inline object _python_fraction(const core.Fraction& value):
    from fractions import Fraction as _PythonFraction

    return _PythonFraction(value.numerator(), value.denominator())
