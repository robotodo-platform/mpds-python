# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
from typing import Any, Callable, Generic, Tuple, TypeVar


_Comparable = Any


_ComparableT = TypeVar("_ComparableT", bound=_Comparable)



@functools.total_ordering
@dataclasses.dataclass(frozen=True, slots=True)
class Interval(Generic[_ComparableT]):
    r"""
    Open/closed interval.
    """

    begin: _ComparableT
    end: _ComparableT
    inclusive: Tuple[bool, bool] = (True, True)

    def math_repr(self, repr: Callable[[Any], str] = str) -> str:
        left_bracket = "[" if self.inclusive[0] else "("
        right_bracket = "]" if self.inclusive[1] else ")"
        return f"{left_bracket}{repr(self.begin)}, {repr(self.end)}{right_bracket}"

    @property
    def _order_key(self):
        left_open = not self.inclusive[0]
        right_closed = self.inclusive[1]
        return self.begin, left_open, self.end, right_closed

    def __lt__(self, other: "Interval[_ComparableT] | _ComparableT") -> bool:
        other = self._cast(other)
        return self._order_key < other._order_key

    def __eq__(self, other: "Interval[_ComparableT] | _ComparableT") -> bool:
        other = self._cast(other)
        return self._order_key == other._order_key

    @classmethod
    def _cast(cls, other: "Interval[_ComparableT] | _ComparableT") -> "Interval[_ComparableT]":
        match other:
            case Interval():
                return other
            case _:
                return Interval(other, other, inclusive=(True, True))

    @classmethod
    def enclose(cls, *intervals: "Interval[_ComparableT]"):
        r"""
        TODO doc

        >>> Interval.enclose(Interval(0, 1, inclusive=(True, True)))
        Interval(begin=0, end=1, inclusive=(True, True))
        >>> Interval.enclose(
        ...     Interval(0, 1, inclusive=(True, True)),
        ...     Interval(2, 3, inclusive=(True, True)),
        ... )
        Interval(begin=0, end=3, inclusive=(True, True))

        """

        if not intervals:
            raise ValueError("At least one interval is required")

        # Empty intervals contribute no points to the hull.
        intervals = [interval for interval in intervals if not interval.is_empty]
        if not intervals:
            raise ValueError("Cannot take convex hull of only empty intervals")

        begin = min(interval.begin for interval in intervals)
        end = max(interval.end for interval in intervals)

        # The hull includes the left endpoint iff some interval that starts
        # at the leftmost begin actually includes that endpoint.
        begin_inclusive = any(
            interval.begin == begin and interval.inclusive[0]
            for interval in intervals
        )

        # Same idea for the right endpoint.
        end_inclusive = any(
            interval.end == end and interval.inclusive[1]
            for interval in intervals
        )

        return cls(
            begin=begin,
            end=end,
            inclusive=(begin_inclusive, end_inclusive),
        )

    @property
    def is_empty(self):
        r"""
        Whether the interval is empty.

        >>> Interval(0, 0).is_empty
        False
        >>> import fractions
        >>> Interval(
        ...     begin=34.5,
        ...     end=fractions.Fraction(69, 2),
        ...     inclusive=(True, False),
        ... ).is_empty
        True
        """

        return not (self.begin < self.end or (
            self.begin == self.end and all(self.inclusive)
        ))

    def partition(self, interval: "Interval[_ComparableT] | _ComparableT"):
        r"""
        TODO doc

        >>> Interval(0, 10).partition(Interval(3, 7))
        ... # doctest: +NORMALIZE_WHITESPACE
        (Interval(begin=0, end=3, inclusive=(True, False)),
         Interval(begin=3, end=7, inclusive=(True, True)),
         Interval(begin=7, end=10, inclusive=(False, True)))

        >>> Interval(0, 10).partition(Interval(20, 30))
        (Interval(begin=0, end=10, inclusive=(True, True)), None, None)

        >>> Interval(0, 10).partition(Interval(-5, -1))
        (None, None, Interval(begin=0, end=10, inclusive=(True, True)))

        >>> Interval(0, 10).partition(Interval(-5, 20))
        (None, Interval(begin=0, end=10, inclusive=(True, True)), None)

        >>> Interval(0, 10).partition(Interval(10, 20))
        ... # doctest: +NORMALIZE_WHITESPACE
        (Interval(begin=0, end=10, inclusive=(True, False)),
         Interval(begin=10, end=10, inclusive=(True, True)),
         None)

        >>> Interval(0, 10).partition(Interval(10, 20, inclusive=(False, True)))
        (Interval(begin=0, end=10, inclusive=(True, True)), None, None)

        >>> Interval(0, 10).partition(Interval(-5, 0))
        ... # doctest: +NORMALIZE_WHITESPACE
        (None,
         Interval(begin=0, end=0, inclusive=(True, True)),
         Interval(begin=0, end=10, inclusive=(False, True)))

        >>> Interval(0, 10).partition(Interval(-5, 0, inclusive=(True, False)))
        (None, None, Interval(begin=0, end=10, inclusive=(True, True)))
        """

        def _boundary_is_strictly_before(
            left: tuple[_Comparable, bool],
            right: tuple[_Comparable, bool],
        ) -> bool:
            return left[0] < right[0] or (
                left[0] == right[0] and not (left[1] and right[1])
            )

        interval = self._cast(interval)

        begin, begin_inclusive = max(
            (self.begin, self.inclusive[0]),
            (interval.begin, interval.inclusive[0]),
            key=lambda x: (x[0], not x[1]),
        )
        end, end_inclusive = min(
            (self.end, self.inclusive[1]),
            (interval.end, interval.inclusive[1]),
            key=lambda x: (x[0], x[1]),
        )

        middle = Interval(
            begin=begin,
            end=end,
            inclusive=(begin_inclusive, end_inclusive),
        )

        if middle.is_empty:
            # interval is completely to the left of self
            if _boundary_is_strictly_before(
                (interval.end, interval.inclusive[1]),
                (self.begin, self.inclusive[0]),
            ):
                return None, None, self

            # interval is completely to the right of self
            return self, None, None

        left = Interval(
            begin=self.begin,
            end=middle.begin,
            inclusive=(self.inclusive[0], not middle.inclusive[0]),
        )
        if left.is_empty:
            left = None

        right = Interval(
            begin=middle.end,
            end=self.end,
            inclusive=(not middle.inclusive[1], self.inclusive[1]),
        )
        if right.is_empty:
            right = None

        return left, middle, right

    def slice(self, interval: "Interval[_ComparableT] | _ComparableT"):
        _, middle, _ = self.partition(interval)
        return middle

    # TODO mv encloses
    def contains(self, interval: "Interval[_ComparableT] | _ComparableT"):
        r"""
        Whether ``self`` fully contains ``interval``.

        :param interval:
            The interval or point to test.
        :returns:
            ``True`` if every point in ``interval`` is also in ``self``.

        >>> Interval(0, 10).contains(Interval(3, 7))
        True
        >>> Interval(0, 10, inclusive=(True, False)).contains(Interval(10, 10))
        False
        >>> Interval(0, 10).contains(Interval(10, 10))
        True
        >>> Interval(0, 10).contains(Interval(100, 100, inclusive=(False, False)))
        True
        """

        interval = self._cast(interval)

        if interval.is_empty:
            return True

        if self.is_empty:
            return False

        return (
            not self._boundary_is_strictly_before(
                (interval.begin, interval.inclusive[0]),
                (self.begin, self.inclusive[0]),
            )
            and not self._boundary_is_strictly_before(
                (self.end, self.inclusive[1]),
                (interval.end, interval.inclusive[1]),
            )
        )

    @classmethod
    def _boundary_is_strictly_before(
        cls,
        left: tuple[_ComparableT, bool],
        right: tuple[_ComparableT, bool],
    ) -> bool:
        return left[0] < right[0] or (
            left[0] == right[0] and not (left[1] and right[1])
        )

    def is_left_of(self, other: "Interval[_ComparableT] | _ComparableT") -> bool:
        other = self._cast(other)
        return self._boundary_is_strictly_before(
            (self.end, self.inclusive[1]),
            (other.begin, other.inclusive[0]),
        )

    def is_right_of(self, other: "Interval[_ComparableT] | _ComparableT") -> bool:
        other = self._cast(other)
        return self._boundary_is_strictly_before(
            (other.end, other.inclusive[1]),
            (self.begin, self.inclusive[0]),
        )

    @classmethod
    def intersect(cls, *intervals: "Interval[_ComparableT]") -> "Interval[_ComparableT]":
        r"""
        Return the intersection of one or more intervals.

        :param intervals:
            The intervals to intersect.
        :returns:
            The intersection of ``intervals``. If the intersection is
            empty, an empty :class:`Interval` is returned.

        Examples
        --------

        >>> Interval.intersect(Interval(0, 10), Interval(3, 7))
        Interval(begin=3, end=7, inclusive=(True, True))

        >>> Interval.intersect(
        ...     Interval(0, 10, inclusive=(True, False)),
        ...     Interval(10, 20, inclusive=(True, True))
        ... )
        Interval(begin=10, end=10, inclusive=(False, False))

        >>> Interval.intersect(Interval(0, 10), Interval(10, 20, inclusive=(False, True)))
        Interval(begin=10, end=10, inclusive=(False, False))

        >>> Interval.intersect(Interval(0, 10), Interval(10, 20, inclusive=(True, True)))
        Interval(begin=10, end=10, inclusive=(True, True))

        >>> Interval.intersect(Interval(0, 10), Interval(11, 20))
        Interval(begin=11, end=10, inclusive=(True, True))

        >>> Interval.intersect(Interval(0, 0, inclusive=(False, False)), Interval(0, 0))
        Interval(begin=0, end=0, inclusive=(False, False))

        >>> Interval.intersect(
        ...     Interval(0, 5, inclusive=(False, True)),
        ...     Interval(0, 5, inclusive=(True, False))
        ... )
        Interval(begin=0, end=5, inclusive=(False, False))

        >>> Interval.intersect(Interval(0, 10), Interval(3, 8), Interval(5, 12))
        Interval(begin=5, end=8, inclusive=(True, True))
        """

        if not intervals:
            raise ValueError("At least one interval is required")

        begin, begin_inclusive = max(
            (
                (interval.begin, interval.inclusive[0])
                for interval in intervals
            ),
            key=lambda x: (x[0], not x[1]),
        )
        end, end_inclusive = min(
            (
                (interval.end, interval.inclusive[1])
                for interval in intervals
            ),
            key=lambda x: (x[0], x[1]),
        )

        if begin == end:
            begin_inclusive = end_inclusive = (
                begin_inclusive and end_inclusive
            )

        return cls(
            begin=begin,
            end=end,
            inclusive=(begin_inclusive, end_inclusive),
        )

    def intersects(self, other: "Interval[_ComparableT]") -> bool:
        r"""
        Whether two intervals intersect.

        >>> Interval(0, 10).intersects(Interval(5, 15))
        True
        >>> Interval(0, 10, inclusive=(True, False)).intersects(
        ...     Interval(10, 20, inclusive=(True, True))
        ... )
        False
        >>> Interval(0, 10, inclusive=(True, True)).intersects(
        ...     Interval(10, 20, inclusive=(True, True))
        ... )
        True
        >>> Interval(0, 0, inclusive=(False, False)).intersects(
        ...     Interval(0, 10)
        ... )
        False
        >>> Interval(3, 7).intersects(Interval(7, 7))
        True
        >>> Interval(3, 7, inclusive=(True, False)).intersects(Interval(7, 7))
        False
        """

        if self.is_empty or other.is_empty:
            return False

        if self.end < other.begin:
            return False
        if other.end < self.begin:
            return False

        if self.end == other.begin:
            return self.inclusive[1] and other.inclusive[0]
        if other.end == self.begin:
            return other.inclusive[1] and self.inclusive[0]

        return True

    # TODO does this belong here??
    def clamp(self, value: _ComparableT) -> _ComparableT:
        assert self.inclusive == (True, True)
        return max(self.begin, min(value, self.end))
