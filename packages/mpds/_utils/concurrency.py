# SPDX-License-Identifier: Apache-2.0

import queue
import threading
import concurrent.futures
from typing import Callable, Iterable, Iterator, TypeVar, Type


_T = TypeVar("_T")


def concurrent_iter(
    factory: Callable[[], Iterable[_T]],
    executor: concurrent.futures.ThreadPoolExecutor,
) -> Iterator[_T]:
    class End:
        pass

    should_stop = threading.Event()
    item_queue = queue.SimpleQueue[_T | Type[End]]()

    def worker():
        try:
            iterable = factory()
            iterator = iter(iterable)
            while not should_stop.is_set():
                try:
                    item = next(iterator)
                    item_queue.put(item)
                except StopIteration:
                    break
        finally:
            item_queue.put(End)
    
    future = executor.submit(worker)

    try:
        while True:
            item = item_queue.get()
            if item is End:
                break
            yield item
    finally:
        should_stop.set()
        future.result()
