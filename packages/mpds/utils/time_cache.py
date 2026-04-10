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
        return inclusive_len < 0 or (inclusive_len == 0 and not all(self.inclusive))

    def slice(self, interval: "Interval"):
        begin_new = max(self.begin, interval.begin)
        end_new = min(self.end, interval.end)
        inclusive_new = (
            (interval.inclusive[0] and self.inclusive[0]) if begin_new == self.begin else interval.inclusive[0],
            (interval.inclusive[1] and self.inclusive[1]) if end_new == self.end else interval.inclusive[1],
        )
        return Interval(
            begin=begin_new,
            end=end_new,
            inclusive=inclusive_new,
        )
    
    def contains(self, interval: "Interval"):
        return self.slice(interval).is_empty == False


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
        # TODO
        if interval is not None:
            raise NotImplementedError("TODO")
        self._interval = interval

    def __repr__(self):
        return f"{Segment.__name__}({self._frames!r})"
    
    def __iter__(self):
        return self._frames.__iter__()
    
    @property
    def is_empty(self):
        return len(self._frames) <= 0
    
    @property
    def begin(self):
        if len(self._frames) <= 0:
            # TODO
            raise NotImplementedError
        return self._key_func(self._frames[0])

    @property
    def end(self):
        if len(self._frames) <= 0:
            # TODO
            raise NotImplementedError
        return self._key_func(self._frames[-1])
    
    # TODO
    @property
    def interval(self):
        return Interval(
            begin=self.begin,
            end=self.end,
            inclusive=(True, True),
        )

    def _get_index_range(self, interval: Interval):
        bisect_begin = (bisect.bisect_left if interval.inclusive[0] else bisect.bisect_right)
        bisect_end = (bisect.bisect_right if interval.inclusive[1] else bisect.bisect_left)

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
    
    def slice(self, interval: Interval):
        index_begin, index_end = self._get_index_range(interval)

        return Segment(
            frames=self._frames[index_begin:index_end],
            frames_is_sorted=True,
            key_func=self._key_func,
        )
    
    def split(self, interval: Interval):
        index_begin, index_end = self._get_index_range(interval)

        return [
            Segment(
                frames=frames,
                frames_is_sorted=True,
                key_func=self._key_func,
            )
            for frames in (self._frames[:index_begin], self._frames[index_end:])
            if len(frames) > 0
        ]
    

class SegmentSet(Generic[_FrameT]):
    def __init__(self, initial_segments: Iterable[Segment[_FrameT]] = []):
        r"""
        TODO doc
        
        """

        self._segments = SortedList[Segment](
            initial_segments, 
            key=lambda segment: segment.begin,
        )

    def __repr__(self):
        return f"""{SegmentSet.__name__}({list(self._segments)!r})"""
    
    def __iter__(self):
        return self._segments.__iter__()

    def _get_segment_index(
        self,
        begin: _Comparable, 
    ):
        segments = self._segments

        segment_index = segments.bisect_key_left(begin)
        while segment_index > 0 and segments[segment_index - 1].end >= begin:
            segment_index -= 1

        return segment_index
    
    def _get_segments_in_range(
        self,
        begin: _Comparable,
        end: _Comparable,
        inclusive: Tuple[bool, bool] = (True, True),
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet([
        ...     Segment(range(0, 3)),
        ...     Segment(range(2, 4)),
        ... ])
        >>> segments._get_segments_in_range(1, 30)
        [(Segment([1]), 0), (Segment([2]), 1), (Interval(begin=3, end=30, inclusive=(True, True)), 2)]
        >>> segments._get_segments_in_range(20, 30)
        [(Interval(begin=20, end=30, inclusive=(True, True)), 2)]

        """

        candidate_segments = list[tuple[Segment | Interval, int]]()

        segments = self._segments
        segment_index = self._get_segment_index(begin=begin)

        cursor = begin
        while (
            segment_index < len(segments)
            and (current_segment := segments[segment_index]).begin <= end
        ):
            current_segment: Segment

            if current_segment.end < begin:
                segment_index += 1
                continue

            # uncovered region before this segment
            if cursor < current_segment.begin:
                _candidate_segment_begin = cursor
                _candidate_segment_end = min(current_segment.begin, end)
                candidate_segments.append((
                    Interval(
                        begin=_candidate_segment_begin,
                        end=_candidate_segment_end,
                    ),
                    segment_index,
                ))

            # TODO handle segments with closed intervals
            # covered region: yield the existing segment clipped to [begin, end]
            covered_begin = max(current_segment.begin, begin)
            covered_end = min(current_segment.end, end)
            if covered_begin <= covered_end:
                candidate_segments.append((
                    current_segment.slice(
                        Interval(
                            begin=covered_begin,
                            end=covered_end,
                            inclusive=(True, True),                            
                        )
                    ),
                    segment_index,
                ))
                cursor = max(cursor, covered_end)

            if cursor > end:
                break

            segment_index += 1

        if cursor < end:
            _candidate_segment_begin = cursor
            _candidate_segment_end = end
            candidate_segments.append((
                Interval(
                    begin=_candidate_segment_begin,
                    end=_candidate_segment_end,
                ),
                segment_index,
            ))

        candidate_segments_intervals = [
            Interval(_segment.begin, _segment.end, inclusive=[True, False])
            for _segment, _ in candidate_segments
            if not _segment.is_empty
        ]
        if len(candidate_segments_intervals) > 0:
            #
            segment_begin = candidate_segments_intervals[0]
            segment_begin.begin = begin
            segment_begin.inclusive[0] = inclusive[0]
            #
            segment_end = candidate_segments_intervals[-1]
            segment_end.end = end
            segment_end.inclusive[-1] = inclusive[-1]

        result_candidate_segments = list[tuple[Segment | Interval, int]]()
        for (_candidate_segment, _segment_index), _candidate_interval in zip(
            candidate_segments, 
            candidate_segments_intervals,
        ):
            _candidate_segment = _candidate_segment.slice(_candidate_interval)
            if _candidate_segment.is_empty:
                continue
            result_candidate_segments.append((_candidate_segment, _segment_index))
        return result_candidate_segments
    
    def get(
        self,
        interval: Interval,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet([
        ...     Segment(range(0, 3)),
        ...     Segment(range(2, 4)),
        ... ])
        >>> segments.get(Interval(1, 3))
        [Segment([1]), Segment([2, 3])]
        >>> segments.get(Interval(5, 15))
        [Interval(begin=5, end=15, inclusive=(True, True))]

        """

        return [
            segment
            for segment, _ in self._get_segments_in_range(
                begin=interval.begin,
                end=interval.end,
                inclusive=interval.inclusive,
            )
        ]

    def update(self, segments: Iterable[Segment[_FrameT]]):
        r"""
        TODO doc
        
        """

        self._segments.update(
            _segment 
            for _segment in segments 
            if not _segment.is_empty and not self.contains(_segment.interval)
        )

    def delete(
        self,
        interval: Interval,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet([
        ...     Segment(range(0, 3)),
        ...     Segment(range(2, 6)),
        ... ])
        >>> segments.delete(Interval(0, 3))
        >>> segments
        SegmentSet([Segment([4, 5])])
        
        """

        segment_indices_to_remove = list[int]()
        segments_to_add = list[Segment]()

        for candidate_segment, candidate_segment_index in self._get_segments_in_range(
            begin=interval.begin, 
            end=interval.end,
            inclusive=interval.inclusive,
        ):
            match candidate_segment:
                case Segment():
                    segment_indices_to_remove.append(candidate_segment_index)
                    segments_to_add.extend(
                        self._segments[candidate_segment_index].split(interval)
                    )

        # TODO NOTE
        for index in reversed(segment_indices_to_remove):
            del self._segments[index]
        self._segments.update(segments_to_add)

    def contains(self, interval: Interval):
        r"""
        TODO doc
        
        """

        for _segment, _ in self._get_segments_in_range(
            begin=interval.begin,
            end=interval.end,
            inclusive=interval.inclusive,
        ):
            match _segment:
                case Segment() as _segment:
                    if _segment.interval.contains(interval):
                        return True
        return False

    def setdefault(
        self,
        interval: Interval,
        default_factory: Callable[[Interval], Segment[_FrameT] | None] = lambda _: None,
    ):
        r"""
        TODO doc

        >>> segments = SegmentSet([
        ...     Segment(range(0, 3)),
        ...     Segment(range(2, 4)),
        ... ])
        >>> segments.setdefault(
        ...     Interval(3, 6), 
        ...     default_factory=lambda interval: Segment(range(interval.begin, interval.end + 1)),
        ... )
        [Segment([3, 4, 5, 6])]
        >>> segments
        SegmentSet([Segment([0, 1, 2]), Segment([2, 3]), Segment([3, 4, 5, 6])])

        """

        candidate_segments = [
            _segment
            for _segment, _ 
            in self._get_segments_in_range(
                begin=interval.begin, 
                end=interval.end,
                inclusive=interval.inclusive,
            )
        ]

        result_segments = list[Segment]()

        for _candidate_segment in candidate_segments:
            match _candidate_segment:
                case Segment() as _pending_segment:
                    _result_segment = _pending_segment  
                case Interval() as _pending_interval:
                    _result_segment = default_factory(_pending_interval)
                    if _result_segment is None:
                        continue
                    self.update([_result_segment])
                case _:
                    raise RuntimeError("Impossible")
            if _result_segment is not None:
                result_segments.append(_result_segment)

        return result_segments
