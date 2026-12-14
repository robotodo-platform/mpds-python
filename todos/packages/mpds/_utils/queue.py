# SPDX-License-Identifier: Apache-2.0

import threading
import collections
import queue
from typing import Callable, Generic, TypeVar

from sortedcontainers import SortedDict


_KeyT = TypeVar("_KeyT")


_ValueT = TypeVar("_ValueT")


class CompletionQueue(Generic[_KeyT, _ValueT]):
    """
    Head-of-line time-keyed queue
    with approximate lookup and ordered draining.
    """

    def __init__(
        self,
        tolerance: _KeyT | None = None,
        default_factory: Callable[[], _ValueT] | None = None,
    ):
        r"""
        Create a frame queue with the specified tolerance and default factory.

        :param tolerance:
            The maximum allowed time difference for approximate lookups.
            If not provided or ``None``, only exact time matches
            will be returned.
        :param default_factory:
            A callable that creates a default item for use when a lookup fails.
            If not provided or ``None``,
            lookups that fail to find a nearby item will raise a ``KeyError``.
        """

        self._tolerance = tolerance
        self._default_factory = default_factory
        # TODO optimize
        self._frames_by_time = SortedDict[_KeyT, _ValueT]()

    def __len__(self) -> int:
        r"""
        Get the number of items in the queue.

        :return: The number of items in the queue.
        """

        return len(self._frames_by_time)

    def _get_nearest_time(self, target_time: _KeyT) -> _KeyT | None:
        r"""
        Get the time key nearest to the target time within tolerance.
        Average time complexity: ``O(log n)``
        due to bisect and constant checks of neighbors.

        :param target_time:
            The target time to find the nearest key for.
        :return:
            The nearest time key within tolerance,
            or ``None`` if no such key exists.
        """

        if self._tolerance is None:
            if target_time not in self._frames_by_time.keys():
                return None
            return target_time

        insertion_index = self._frames_by_time.bisect_left(target_time)

        best_key = None
        best_distance = None

        # candidate on the right (>= target_time)
        if insertion_index < len(self._frames_by_time):
            right_key = self._frames_by_time.keys()[insertion_index]
            right_distance = right_key - target_time
            if right_distance <= self._tolerance:
                best_key = right_key
                best_distance = right_distance

        # candidate on the left (< target_time)
        if insertion_index > 0:
            left_key = self._frames_by_time.keys()[insertion_index - 1]
            left_distance = target_time - left_key
            if left_distance <= self._tolerance and (
                best_distance is None or left_distance < best_distance
            ):
                best_key = left_key
                best_distance = left_distance

        return best_key

    def __getitem__(self, time_approx: _KeyT) -> _ValueT:
        r"""
        Get the item closest to the time
        specified within the tolerance specified at initialization.

        :param time_approx: The approximate time to look up.
        :raises KeyError:
            If no default factory is provided
            and no item is found within the tolerance.
        :return: The item closest to the specified time within the tolerance.
        """

        target_time = time_approx
        nearest_key = self._get_nearest_time(target_time)
        if nearest_key is None:
            if self._default_factory is None:
                raise KeyError(target_time)
            nearest_key = target_time
            self._frames_by_time[nearest_key] = self._default_factory()
        return self._frames_by_time[nearest_key]

    def pop(
        self,
        done_func: Callable[[_KeyT, _ValueT], bool] | None = None,
    ) -> tuple[_KeyT, _ValueT] | None:
        """
        Remove one item from the queue and return (time, item),
        or ``None`` if no item is ready to be popped.

        :param done_func:
            Function to check if an item is ready to be popped.
            If not provided or ``None``, all items are considered ready.
        :raises queue.Empty:
            If the queue is empty.
        :return:
            The earliest-time (time, item) pair if ready, else ``None``.
        """

        if len(self._frames_by_time) == 0:
            raise queue.Empty()

        earliest_time, earliest_item = self._frames_by_time.peekitem(0)

        if done_func is not None:
            if not done_func(earliest_time, earliest_item):
                return None

        self._frames_by_time.popitem(0)
        return earliest_time, earliest_item


_T = TypeVar("_T")


class QueueClosed(Exception):
    pass


class ClosableQueue(Generic[_T]):
    __slots__ = ("_items", "_condition", "_closed")

    def __init__(self) -> None:
        self._items: collections.deque[_T] = collections.deque()
        self._condition = threading.Condition()
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    def put(self, item: _T) -> None:
        with self._condition:
            if self._closed:
                raise QueueClosed()

            self._items.append(item)
            self._condition.notify()

    def get(self) -> _T:
        with self._condition:
            while not self._items:
                if self._closed:
                    raise QueueClosed()

                self._condition.wait()

            return self._items.popleft()

    def close(self, immediate: bool = False) -> None:
        with self._condition:
            if immediate:
                self._items.clear()

            if self._closed:
                if immediate:
                    self._condition.notify_all()
                return

            self._closed = True
            self._condition.notify_all()