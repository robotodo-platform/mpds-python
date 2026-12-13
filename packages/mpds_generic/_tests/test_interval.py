# SPDX-License-Identifier: Apache-2.0
"""Coordinate interval selection behavior."""

from fractions import Fraction

import pytest

from mpds_generic.primitives.interval import Interval
from mpds_generic.dataset.protocol import Selection, compose_selections


@pytest.mark.parametrize(
    ("inclusive", "at_begin", "at_end"),
    [
        ((True, True), True, True),
        ((True, False), True, False),
        ((False, True), False, True),
        ((False, False), False, False),
    ],
)
def test_endpoint_inclusivity(inclusive, at_begin, at_end):
    interval = Interval(Fraction(2), Fraction(8), inclusive=inclusive)
    assert not interval.is_empty
    assert interval.contains(Fraction(2)) is at_begin
    assert interval.contains(Fraction(5))
    assert interval.contains(Fraction(8)) is at_end
    assert not interval.contains(Fraction(1))
    assert not interval.contains(Fraction(9))


def test_empty_and_single_point_intervals():
    assert not Interval(2, 2).is_empty
    assert Interval(2, 2).contains(2)

    for inclusive in ((True, False), (False, True), (False, False)):
        interval = Interval(2, 2, inclusive=inclusive)
        assert interval.is_empty
        assert not interval.contains(2)

    assert Interval(3, 2).is_empty
    assert not Interval(3, 2).contains(2)


def test_coordinate_types_need_only_comparison():
    interval = Interval("a", "c", inclusive=(False, True))
    assert not interval.contains("a")
    assert interval.contains("b")
    assert interval.contains("c")


def test_unbounded_interval_operations():
    left = Interval(None, "c", (False, False))
    right = Interval("b", None)
    assert left.contains("a") and not left.contains("c")
    assert right.contains("z") and not right.contains("a")
    assert Interval.intersect(left, right) == Interval("b", "c", (True, False))
    assert Interval.enclose(left, right).contains(Interval(None, None))
    assert Interval(None, None) == Interval(None, None, (False, False))
    assert hash(Interval(None, None)) == hash(Interval(None, None, (False, False)))
    assert left.contains(Interval(None, "c", (False, False)))
    assert left.intersects(right)
    assert not left.intersects(Interval("c", None))
    assert compose_selections(Selection(["a", "b", "c"]), Selection(left)).coords == ["a", "b"]


def test_selection_is_canonical_and_composes_coordinate_and_column_constraints():
    selection = compose_selections(
        Selection(Interval(Fraction(0), Fraction(2), (False, True)),
                  ["camera", "state"]),
        Selection(Interval(Fraction(1), Fraction(3), (True, False)),
                  ["state"]),
    )
    assert selection == Selection(
        Interval(Fraction(1), Fraction(2)), ("state",)
    )
    assert selection.contains(Fraction(1), ["state"])
    assert not selection.contains(Fraction(1), ["camera"])
    assert not selection.contains(Fraction(0), ["state"])
    assert selection.left == Fraction(1)
    assert selection.is_left_of_or_at(Fraction(2))


def test_documented_interval_operations():
    import doctest
    from mpds_generic.primitives import interval

    result = doctest.testmod(interval)
    assert result.failed == 0
