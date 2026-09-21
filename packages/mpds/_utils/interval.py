# SPDX-License-Identifier: Apache-2.0

import functools
import bisect
import dataclasses
from typing import Any, Callable, TypeVar, Generic, Iterable, Tuple, Sequence

from sortedcontainers import SortedList


_Comparable = Any


_ComparableT = TypeVar("_ComparableT", bound=_Comparable)


_FrameT = TypeVar("_FrameT")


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
        ...     begin=34.3,
        ...     end=fractions.Fraction(343, 10),
        ...     inclusive=(True, False),
        ... ).is_empty
        True
        """

        inclusive_len = self.end - self.begin
        return inclusive_len < 0 or (
            inclusive_len == 0 and not all(self.inclusive)
        )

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
    

class Segment(Generic[_FrameT]):
    r"""
    Closed interval of frames with range :math:`[\text{begin}, \text{end}]`,
    where :math:`\text{begin}` and :math:`\text{end}`
    are derived from the frames in the segment using a key function.
    """

    __slots__ = ["_frames", "_key_func", "_interval"]

    def __init__(
        self,
        frames: Sequence[_FrameT],
        frames_is_sorted: bool = False,
        key_func: Callable[[_FrameT], Interval | _Comparable] = lambda x: x,
        interval: Interval | None = None,
    ):
        def _interval_key_func(frame: _FrameT):
            key = key_func(frame)
            return Interval._cast(key)

        self._frames = frames
        if not frames_is_sorted:
            self._frames = sorted(
                frames, 
                key=lambda x, _interval_key_func=_interval_key_func: _interval_key_func(x).begin,
            )
        self._key_func = _interval_key_func
        self._interval = interval

    def __repr__(self):
        return f"{Segment.__name__}({self._frames!r})"

    def __iter__(self):
        return self._frames.__iter__()

    def _get_index_range(self, interval: Interval):
        key_begin = lambda frame: self._key_func(frame).begin

        index_begin = bisect.bisect_left(
            self._frames,
            interval.begin,
            key=key_begin,
        )

        while (
            index_begin > 0
            and self._key_func(self._frames[index_begin - 1]).intersects(interval)
        ):
            index_begin -= 1

        while (
            index_begin < len(self._frames)
            and not self._key_func(self._frames[index_begin]).intersects(interval)
        ):
            index_begin += 1

        index_end = bisect.bisect_right(
            self._frames,
            interval.end,
            key=key_begin,
        )

        while (
            index_end > index_begin
            and not self._key_func(self._frames[index_end - 1]).intersects(interval)
        ):
            index_end -= 1

        return index_begin, index_end

    @property
    def is_empty(self):
        return len(self._frames) <= 0

    @property
    def interval(self):
        extrinsic_interval = self._interval

        intrinsic_interval = None
        if len(self._frames) > 0:
            intrinsic_interval = Interval.enclose(
                self._key_func(self._frames[0]), 
                self._key_func(self._frames[-1]),
            )
            return intrinsic_interval

        intervals = [
            interval 
            for interval in (extrinsic_interval, intrinsic_interval) 
            if interval is not None
        ]
        if len(intervals) == 0:
            return None
        return Interval.enclose(*intervals)

    def partition(
        self, interval: Interval
    ) -> Tuple["Segment", "Segment", "Segment"]:
        index_begin, index_end = self._get_index_range(interval)
        interval_left, interval_middle, interval_right = (
            self.interval.partition(interval)
        )

        return (
            Segment(
                frames=self._frames[:index_begin],
                frames_is_sorted=True,
                key_func=self._key_func,
                interval=interval_left,
            ),
            Segment(
                frames=self._frames[index_begin:index_end],
                frames_is_sorted=True,
                key_func=self._key_func,
                interval=interval_middle,
            ),
            Segment(
                frames=self._frames[index_end:],
                frames_is_sorted=True,
                key_func=self._key_func,
                interval=interval_right,
            ),
        )

    def slice(self, interval: Interval):
        r"""
        TODO doc
        
        >>> Segment([1, 2, 3, 4]).slice(Interval(2, 3))
        Segment([2, 3])

        >>> Segment([1, 2, 3, 4]).slice(
        ...     Interval(begin=2, end=3, inclusive=(False, True))
        ... )
        Segment([3])

        >>> Segment([1, 2, 3, 4]).slice(Interval(0, 10))
        Segment([1, 2, 3, 4])

        >>> Segment([1, 2, 3, 4]).slice(Interval(5, 6))
        Segment([])
        """

        _, middle, _ = self.partition(interval)
        return middle

    def split(self, interval: Interval):
        left, _, right = self.partition(interval)
        return [left, right]


class SegmentSet(Generic[_FrameT]):
    def __init__(self, initial_segments: Iterable[Segment[_FrameT]] = []):
        r"""
        TODO doc

        """

        self._segments = SortedList[Segment](
            initial_segments,
            key=lambda segment: segment.interval.begin,
        )

    def __repr__(self):
        return f"""{SegmentSet.__name__}({list(self._segments)!r})"""

    def __iter__(self):
        return self._segments.__iter__()

    def _get_first_segment_in_interval(self, interval: Interval):
        segments = self._segments

        segment_index = segments.bisect_key_left(interval.begin)

        while segment_index > 0:
            segment_prev: Segment = segments[segment_index - 1]
            if not segment_prev.interval.intersects(interval):
                break
            segment_index -= 1

        return segment_index

    def _get_segments_in_interval(self, interval: Interval):
        r"""
        TODO doc

        >>> segments = SegmentSet(
        ...     [
        ...         Segment(range(0, 3)),
        ...         Segment(range(2, 4)),
        ...     ]
        ... )
        >>> segments._get_segments_in_interval(Interval(1, 30))
        ... # doctest: +NORMALIZE_WHITESPACE
        [(Segment([1, 2]), 0),
         (Segment([3]), 1),
         (Interval(begin=3, end=30, inclusive=(False, True)), 2)]
        >>> segments._get_segments_in_interval(Interval(20, 30))
        [(Interval(begin=20, end=30, inclusive=(True, True)), 2)]
        """

        interval_remaining = interval
        candidate_segments = list[tuple[Segment | Interval, int]]()

        segments = self._segments
        segment_index = self._get_first_segment_in_interval(interval)
        while segment_index < len(segments):
            if interval_remaining is None:
                break

            _segment: Segment = segments[segment_index]
            _interval_left, _segment_interval, _interval_right = (
                interval_remaining.partition(_segment.interval)
            )

            if _interval_left is not None:
                candidate_segments.append((_interval_left, segment_index))
            if _segment_interval is not None:
                candidate_segments.append(
                    (
                        _segment.slice(_segment_interval),
                        segment_index,
                    )
                )

            interval_remaining = _interval_right
            segment_index += 1

        if interval_remaining is not None:
            candidate_segments.append((interval_remaining, segment_index))

        return candidate_segments

    def get(
        self,
        interval: Interval,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet(
        ...     [
        ...         Segment(range(0, 3)),
        ...         Segment(range(2, 4)),
        ...     ]
        ... )
        >>> segments.get(Interval(1, 3))
        [Segment([1, 2]), Segment([3])]
        >>> segments.get(Interval(5, 15))
        [Interval(begin=5, end=15, inclusive=(True, True))]

        """

        return [
            segment for segment, _ in self._get_segments_in_interval(interval)
        ]

    def update(self, segments: Iterable[Segment[_FrameT]]):
        r"""
        TODO doc

        """

        self._segments.update(
            _segment
            for _segment in segments
            if _segment.interval is not None
            and not self.contains(_segment.interval)
        )

    def delete(
        self,
        interval: Interval,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet(
        ...     [
        ...         Segment(range(0, 3)),
        ...         Segment(range(2, 6)),
        ...     ]
        ... )
        >>> segments.delete(Interval(0, 3))
        >>> segments
        SegmentSet([Segment([4, 5])])

        """

        segment_indices_to_remove = list[int]()
        segments_to_add = list[Segment]()

        for (
            candidate_segment,
            candidate_segment_index,
        ) in self._get_segments_in_interval(interval):
            match candidate_segment:
                case Segment():
                    if not interval.contains(candidate_segment.interval):
                        continue                    
                    segment_indices_to_remove.append(candidate_segment_index)
                    segments_to_add.extend(
                        self._segments[candidate_segment_index].split(interval)
                    )

        # NOTE delete backwards to avoid index shifting
        for index in reversed(segment_indices_to_remove):
            del self._segments[index]
        self.update(segments_to_add)

    def contains(self, interval: Interval):
        r"""
        TODO doc

        """

        for _segment, _ in self._get_segments_in_interval(interval):
            match _segment:
                case Interval() as missing:
                    if not missing.is_empty:
                        return False
        return True

    def setdefault(
        self,
        interval: Interval,
        default_factory: Callable[
            [Interval], Segment[_FrameT] | None
        ] = lambda _: None,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet(
        ...     [
        ...         Segment(range(0, 3)),
        ...         Segment(range(2, 4)),
        ...     ]
        ... )
        >>> segments.setdefault(
        ...     Interval(3, 6),
        ...     default_factory=lambda interval: Segment(
        ...         range(
        ...             interval.begin + 1 * (not interval.inclusive[0]),
        ...             interval.end + 1 * (interval.inclusive[1]),
        ...             1,
        ...         )
        ...     ),
        ... )
        [Segment([3]), Segment([4, 5, 6])]
        >>> segments
        SegmentSet([Segment([0, 1, 2]), Segment([2, 3]), Segment([4, 5, 6])])

        """

        result_segments = list[Segment]()

        for _candidate_segment, _ in self._get_segments_in_interval(interval):
            match _candidate_segment:
                case Segment() as _pending_segment:
                    _result_segment = _pending_segment
                case Interval() as _pending_interval:
                    if _pending_interval.is_empty:
                        continue
                    _result_segment = default_factory(_pending_interval)
                    if _result_segment is None:
                        continue
                    # TODO do not slice left/right when left/right has no intervals?
                    _result_segment = _result_segment.slice(_pending_interval)
                    self.update([_result_segment])
                case _:
                    raise RuntimeError("Impossible")
            result_segments.append(_result_segment)

        return result_segments
