# SPDX-License-Identifier: Apache-2.0

import dataclasses
from typing import Protocol, Generic, TypeVar, Any, Callable, Mapping

from sortedcontainers import SortedDict
from intervaltree import Interval, IntervalTree


_TimeFrameCacheTimeT = TypeVar("_TimeFrameCacheTimeT")
_TimeFrameCacheFrameT = TypeVar("_TimeFrameCacheFrameT")


@dataclasses.dataclass
class TimeRange(Generic[_TimeFrameCacheTimeT]):
    time: _TimeFrameCacheTimeT
    duration: _TimeFrameCacheTimeT


class _TimeFrameFactory(Protocol[_TimeFrameCacheTimeT, _TimeFrameCacheFrameT]):
    def __call__(self, time_range: TimeRange) -> (
        tuple[
            TimeRange[_TimeFrameCacheTimeT],
            Mapping[_TimeFrameCacheTimeT, _TimeFrameCacheFrameT],
        ]
    ):
        ...


# TODO async, eviction
class TimeFrameCache(Generic[_TimeFrameCacheTimeT, _TimeFrameCacheFrameT]):
    def __init__(self):
        self._segments = IntervalTree()

    def setdefault(
        self,
        time_range: TimeRange[_TimeFrameCacheTimeT],
        segment_factory: _TimeFrameFactory[_TimeFrameCacheTimeT, _TimeFrameCacheFrameT],
    ):
        time = time_range.time
        duration = time_range.duration

        missing_intervals, _ = _intervaltree_partition(
            tree=self._segments, 
            interval=Interval(begin=time, end=time + duration),
        )
        for missing_interval in missing_intervals:
            missing_interval: Interval
            time_range_new, data_new = segment_factory(
                TimeRange(
                    time=missing_interval.begin,
                    duration=missing_interval.end - missing_interval.begin,
                )
            )
            self._segments.add(
                Interval(
                    begin=time_range_new.time,
                    end=time_range_new.time + time_range_new.duration,
                    data=data_new,
                )                
            )

        complete_intervals = self._segments.overlap(
            begin=time, 
            end=time + duration,
        )
        result = SortedDict()
        for complete_interval in complete_intervals:
            complete_interval: Interval
            data = ...
            match complete_interval.data:
                case SortedDict() as data:
                    data = data
                case _:
                    data = SortedDict(complete_interval.data)
            for data_time in data.irange(
                minimum=time, 
                maximum=time + duration, 
                inclusive=(True, False),
            ):
                result[data_time] = data[data_time]
        return result


def _intervaltree_partition(tree: IntervalTree, interval: Interval):
    r"""
    TODO doc

    >>> tree = IntervalTree([Interval(10, 20, data=12)])
    >>> intervaltree_partition(tree, interval=Interval(5, 25))
    ({Interval(5, 10, None), Interval(20, 25, None)}, {Interval(10, 20, 12)})

    """

    existing_intervals = tree.overlap(interval.begin, interval.end)
    # TODO
    missing_intervals = IntervalTree([interval]) if not interval.is_null() else IntervalTree()

    for overlapping_interval in existing_intervals:
        overlapping_interval: Interval
        missing_intervals.chop(
            max(interval.begin, overlapping_interval.begin),
            min(interval.end, overlapping_interval.end),
        )

    return missing_intervals, existing_intervals
