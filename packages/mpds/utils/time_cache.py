# SPDX-License-Identifier: Apache-2.0

import bisect
import dataclasses
from typing import Any, Callable, TypeVar, Generic, Iterable, Tuple, Sequence

from sortedcontainers import SortedList


_Comparable = Any

_FrameT = TypeVar("_FrameT")


@dataclasses.dataclass(slots=True)
class Interval:
    r"""
    Open/closed interval.
    """

    begin: _Comparable
    end: _Comparable
    inclusive: Tuple[bool, bool] = (True, True)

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

    def partition(self, interval: "Interval | _Comparable"):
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
        
        match interval:
            case Interval():
                pass
            case _ as comparable:
                interval = Interval(comparable, comparable, inclusive=(True, True))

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

    def slice(self, interval: "Interval | _Comparable"):
        _, middle, _ = self.partition(interval)
        return middle

    def contains(self, interval: "Interval | _Comparable"):
        interval_sliced = self.slice(interval)
        return interval_sliced is not None and not interval_sliced.is_empty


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
        key_func: Callable[[_FrameT], _Comparable] = lambda x: x,
        interval: Interval | None = None,
    ):
        self._frames = frames
        if not frames_is_sorted:
            self._frames = sorted(frames, key=key_func)
        self._key_func = key_func
        self._interval = interval

    def __repr__(self):
        return f"{Segment.__name__}({self._frames!r})"

    def __iter__(self):
        return self._frames.__iter__()

    def _get_index_range(self, interval: Interval):
        bisect_begin = (
            bisect.bisect_left if interval.inclusive[0] else bisect.bisect_right
        )
        bisect_end = (
            bisect.bisect_right if interval.inclusive[1] else bisect.bisect_left
        )

        index_begin = bisect_begin(
            self._frames,
            interval.begin,
            key=self._key_func,
        )
        index_end = bisect_end(
            self._frames,
            interval.end,
            key=self._key_func,
        )

        return index_begin, index_end

    @property
    def is_empty(self):
        return len(self._frames) <= 0

    # TODO
    @property
    def interval(self):
        if self._interval is not None:
            # TODO assert overlap
            return self._interval

        if len(self._frames) <= 0:
            return None

        begin = self._key_func(self._frames[0])
        end = self._key_func(self._frames[-1])

        return Interval(
            begin=begin,
            end=end,
            inclusive=(True, True),
        )

    # TODO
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

    def _get_segment_index(self, key: _Comparable):
        segments = self._segments

        segment_index = segments.bisect_key_left(key)
        while (
            segment_index > 0
            and segments[segment_index - 1].interval.end >= key
        ):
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
        segment_index = self._get_segment_index(key=interval.begin)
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
                    segment_indices_to_remove.append(candidate_segment_index)
                    segments_to_add.extend(
                        self._segments[candidate_segment_index].split(interval)
                    )

        # TODO NOTE
        for index in reversed(segment_indices_to_remove):
            del self._segments[index]
        self.update(segments_to_add)

    def contains(self, interval: Interval):
        r"""
        TODO doc

        """

        for _segment, _ in self._get_segments_in_interval(interval):
            match _segment:
                case Segment() as _segment:
                    if _segment.interval.contains(interval):
                        return True
        return False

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
                    self.update([_result_segment])
                case _:
                    raise RuntimeError("Impossible")
            result_segments.append(_result_segment)

        return result_segments
