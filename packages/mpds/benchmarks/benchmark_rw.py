# SPDX-License-Identifier: Apache-2.0

import io
import dataclasses

import numpy
import prefixed
from mpds.dataset import MPDataset
from mpds.benchmarks.utils import BenchmarkTimer


@dataclasses.dataclass
class BenchmarkConfig:
    num_frames: int = 1_000
    image_type: str = "video/ffv1"
    image_resolution: tuple[int, int] = (224, 224)


@dataclasses.dataclass
class BenchmarkResult:
    timer: BenchmarkTimer
    usage_buf_nbytes: int


def benchmark(config: BenchmarkConfig = BenchmarkConfig()):
    benchmark_timer = BenchmarkTimer()

    buffer = io.BytesIO()

    with MPDataset.create(
        buffer,
        metadata={
            "features": {
                "sample_image": {
                    "type": config.image_type,
                },
                "sample_json": {
                    "type": "application/json",
                },
                "sample_tensor": {
                    "type": "application/x-npy",
                }
            }
        },
    ) as dataset:
        for time_s in range(1_000):
            noise = numpy.asarray(
                numpy.random.randint(0, 255, size=(*config.image_resolution, 3)), 
                dtype=numpy.uint8,
            )

            with benchmark_timer.mark("mpds/write_seq/per_frame"):
                dataset.add(
                    time=time_s,
                    data={
                        "sample_image": noise,
                        "sample_json": {"count": time_s},
                        "sample_tensor": time_s,
                    }, 
                )

    with MPDataset.open(buffer) as dataset:
        with benchmark_timer.mark("mpds/read_seq/oneshot"):
            dataset.get(time=0.)

        iter_items = dataset.items(time=0.)
        while True:
            try: 
                with benchmark_timer.mark("mpds/read_seq/per_frame"):
                    next(iter_items)
            except StopIteration:
                break

    return BenchmarkResult(
        timer=benchmark_timer,
        usage_buf_nbytes=buffer.getbuffer().nbytes,
    )


if __name__ == "__main__":
    configs = [
        BenchmarkConfig(
            image_type="video/ffv1",
            image_resolution=(224, 224),
        ),
        BenchmarkConfig(
            image_type="video/h264",
            image_resolution=(224, 224),
        ),
    ]

    for config in configs:
        print(f"benchmarking: {config}")
        benchmark_results = benchmark(config=config)
        print(f"- storage: {prefixed.Float(benchmark_results.usage_buf_nbytes):.2h}bytes")
        print(f"- timing:")
        for line in benchmark_results.timer.describe():
            print(f"  - {line}")