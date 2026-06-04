# SPDX-License-Identifier: Apache-2.0

import queue
import threading
import concurrent.futures
from typing import Callable, Iterable, Iterator, TypeVar, Type


_T = TypeVar("_T")


class _End:
    pass


def concurrent_iter(
    factory: Callable[[], Iterable[_T]],
    executor: concurrent.futures.ThreadPoolExecutor,
) -> Iterator[_T]:
    should_stop = threading.Event()
    item_queue = queue.SimpleQueue()

    def worker():
        try:
            iterable = factory()
            iterator = iter(iterable)
            while not should_stop.is_set():
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                else:
                    item_queue.put(item)
        finally:
            item_queue.put(_End)
    
    future = executor.submit(worker)

    def iterator():
        try:
            while True:
                item = item_queue.get()
                if item is _End:
                    break
                yield item
        finally:
            should_stop.set()
            future.result()

    return iterator()