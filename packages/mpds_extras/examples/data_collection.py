# SPDX-License-Identifier: Apache-2.0

import argparse
import io
import fractions
import time
import itertools
import concurrent.futures
import threading
import contextlib
from typing import Callable, Protocol, Generic, TypeVar, IO

import numpy
from mpds.dataset.stdv1 import MPDataset


_T = TypeVar("_T")


class MySensor(Generic[_T]):
    _executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor()

    def __init__(
        self, 
        name: str, 
        sample_rate: fractions.Fraction,
        data_generator: Callable[[], _T],
    ):
        self._name = name
        self._sample_rate = sample_rate
        self._data_callbacks = set[MySensor[_T]._DataCallback]()

        @contextlib.contextmanager
        def _worker_contextmanager():
            _should_stop = threading.Event()

            def _worker():
                for i in itertools.count():
                    if _should_stop.is_set():
                        break
                    timestamp = fractions.Fraction(i) * self._sample_rate
                    for callback in list(self._data_callbacks):
                        callback(
                            data=data_generator(),
                            timestamp=timestamp,
                        )
                    time.sleep(float(self._sample_rate))

            job = self._executor.submit(_worker)

            yield job

            _should_stop.set()
            job.result()

        self._worker_context = None
        self._worker_contextmanager = _worker_contextmanager

    class _DataCallback(Protocol):
        def __call__(self, data: _T, timestamp: fractions.Fraction) -> None:
            ...

    def start(self):
        if self._worker_context is not None:
            return
        self._worker_context = self._worker_contextmanager()
        self._worker_context.__enter__()

    def stop(self):
        if self._worker_context is None:
            return
        self._worker_context.__exit__(None, None, None)
        self._worker_context = None
    
    def add_data_callback(self, callback: _DataCallback):
        self._data_callbacks.add(callback)

    def remove_data_callback(self, callback: _DataCallback):
        self._data_callbacks.remove(callback)


class MyCamera(MySensor[numpy.ndarray]):
    def __init__(self, name: str, sample_rate: fractions.Fraction, resolution: tuple[int, int] = (240, 424)):
        super().__init__(
            name=name,
            sample_rate=sample_rate,
            data_generator=lambda: numpy.random.randint(0, 256, (*resolution, 3), dtype=numpy.uint8),
        )


class MyIMU(MySensor[numpy.ndarray]):
    def __init__(self, name: str, sample_rate: fractions.Fraction):
        super().__init__(
            name=name,
            sample_rate=sample_rate,
            data_generator=lambda: numpy.random.rand(3),
        )


def main(resource: str | IO | None = None):
    if resource is None:
        resource = io.BytesIO()

    dataset = MPDataset.create(
        resource,
        metadata={
            "features": {
                "camera": {
                    "type": "video/h265",
                    "time_base": str(fractions.Fraction(1, 30)),
                },
                "imu": {
                    "type": "application/x-npy",
                    "time_base": str(fractions.Fraction(1, 100)),
                },
            }
        },
    )

    camera = MyCamera(name="camera", sample_rate=fractions.Fraction(1, 30))
    imu = MyIMU(name="imu", sample_rate=fractions.Fraction(1, 100))

    camera.start()
    imu.start()

    @camera.add_data_callback
    def _(data, timestamp):
        dataset.append(
            time=timestamp,
            data={
                "camera": data,
            },
        )

    @imu.add_data_callback
    def _(data, timestamp):
        dataset.append(
            time=timestamp,
            data={
                "imu": data,
            },
        )

    # collect for 5 seconds: in real world, wait for user input or other termination condition
    time.sleep(5)

    camera.stop()
    imu.stop()
    
    dataset.close()


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--output",
        help="Set the output file (default: %(default)s)",
    )

    args = argparser.parse_args()
    main(resource=args.output)