# SPDX-License-Identifier: Apache-2.0
import pytest

from mpds_generic.interpolators.base import InterpolationOutOfBoundsError
from mpds_generic.interpolators.nearest import NearestInterpolator
from mpds_generic.interpolators.previous import PreviousInterpolator


@pytest.mark.parametrize(("kind", "coords", "expected"), [
    (PreviousInterpolator, [0, 2, 4, 8], [(0, "a"), (2, "a"), (4, "b"), (8, "b")]),
    (NearestInterpolator, [-1, 0, 2, 4, 8], [(-1, "a"), (0, "a"), (2, "a"), (4, "b"), (8, "b")]),
])
def test_interpolation_boundaries_and_finish(kind, coords, expected):
    interpolator = kind(coords)
    interpolator.push(0, "a")
    actual = list(interpolator.drain())
    interpolator.push(4, "b")
    actual.extend(interpolator.drain())
    interpolator.finish()
    actual.extend(interpolator.drain())
    assert actual == expected
    interpolator.finish()
    assert list(interpolator.drain()) == []
    with pytest.raises(RuntimeError):
        interpolator.push(5, "c")


@pytest.mark.parametrize("kind", [PreviousInterpolator, NearestInterpolator])
def test_missing_input_cannot_satisfy_requested_coordinates(kind):
    with pytest.raises(InterpolationOutOfBoundsError):
        kind([1]).finish()
    empty = kind([])
    empty.finish()
    assert list(empty.drain()) == []


@pytest.mark.parametrize("kind", [PreviousInterpolator, NearestInterpolator])
def test_unordered_inputs_are_rejected(kind):
    interpolator = kind([1])
    interpolator.push(0, "a")
    with pytest.raises(ValueError):
        interpolator.push(-1, "b")
    unordered = kind([2, 1])
    unordered.push(0, "a")
    with pytest.raises(ValueError):
        unordered.finish()
