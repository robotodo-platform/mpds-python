# SPDX-License-Identifier: Apache-2.0

import io
import dataclasses
import fractions
import logging
import argparse
import sys

from mpds_extras.benchmarks import _requirements

with _requirements.check_imports():
    import numpy
    import prefixed
    import tqdm.auto
    from mpds.device import mp_use_device, mp_devices_available
    from mpds.dataset import MPDataset
    from mpds_extras.benchmarks._utils import BenchmarkTimer


@dataclasses.dataclass
class BenchmarkConfig:
    num_frames: int = 1_000
    time_base: fractions.Fraction = fractions.Fraction(1, 30)
    image_type: str = "video/ffv1"
    image_resolution: tuple[int, int] = (224, 224)
    enable_cache: bool = False


@dataclasses.dataclass
class BenchmarkResult:
    timer: BenchmarkTimer
    usage_buf_nbytes: int

    def describe(self) -> str:
        with io.StringIO() as output:
            print(
                f"- storage: {prefixed.Float(self.usage_buf_nbytes):.2h}bytes",
                file=output,
            )
            print("- timing:", file=output)
            for line in self.timer.describe():
                print(f"  - {line}", file=output)
            return output.getvalue()


def benchmark(config: BenchmarkConfig = BenchmarkConfig()):
    benchmark_timer = BenchmarkTimer()

    buffer = io.BytesIO()

    with MPDataset.create(
        buffer,
        metadata={
            "features": {
                "sample_image": {
                    "type": config.image_type,
                    "time_base": str(config.time_base),
                },
                "sample_json": {
                    "type": "application/json",
                    "time_base": str(config.time_base),
                },
                "sample_tensor": {
                    "type": "application/x-npy",
                    "time_base": str(config.time_base),
                },
            }
        },
    ) as dataset:
        # TODO logging
        for time_s in tqdm.auto.tqdm(
            range(config.num_frames), desc="progress: mpds/write_seq"
        ):
            noise = numpy.asarray(
                numpy.random.randint(
                    0, 255, size=(*config.image_resolution, 3)
                ),
                dtype=numpy.uint8,
            )

            with benchmark_timer.mark("mpds/write_seq/per_frame"):
                dataset.add(
                    time=config.time_base * time_s,
                    data={
                        "sample_image": noise,
                        "sample_json": {"count": time_s},
                        "sample_tensor": time_s,
                    },
                )

    with MPDataset.open(buffer) as dataset:
        with tqdm.auto.tqdm(desc="progress: mpds/read_oneshot") as pbar:
            with benchmark_timer.mark("mpds/read_oneshot"):
                dataset.get(time=0.0)
            pbar.update()

        # TODO
        dataset.cache.enabled = config.enable_cache
        for time in tqdm.auto.tqdm(
            numpy.linspace(0.0, float(dataset.duration or 0)),
            desc="progress: mpds/read_seq_per_window_10s",
        ):
            with benchmark_timer.mark("mpds/read_seq_per_window_10s"):
                # TODO FIXME
                # lookahead 10s
                # dataset.cache.fetch(time=time, duration=10)
                dataset.get(time=time, duration=10.0)

        iter_items = dataset.items(time=0.0)
        with tqdm.auto.tqdm(desc="progress: mpds/read_seq_per_frame") as pbar:
            while True:
                try:
                    with benchmark_timer.mark("mpds/read_seq_per_frame"):
                        next(iter_items)
                except StopIteration:
                    break
            pbar.update()

    return BenchmarkResult(
        timer=benchmark_timer,
        usage_buf_nbytes=buffer.getbuffer().nbytes,
    )


def benchmark_cli(argv: list[str] = []):
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: %(default)s)",
    )
    argparser.add_argument(
        "--device",
        action="append",
        default=None,
        choices=mp_devices_available(),
        help="Specify the device to use for benchmarking (default: no device)",
    )
    argparser.add_argument(
        "--num-frames",
        type=int, 
        default=100,
        help="Number of frames (default: %(default)s)",
    )
    argparser.add_argument(
        "--enable-cache", 
        type=bool,
        help="Whether to enable cache for read benchmarks (default: False)",
    )
    argparser.add_argument(
        "--video-type",
        action="append",
        default=None,
        # TODO rm
        # choices=["video/ffv1", "video/h264", "video/h265", "video/h265; lossless=true"],
        help="Specify the video type to benchmark (default: all supported video types)",
    )
    args = argparser.parse_args(argv)

    if args.device is None:
        args.device = [None]

    if args.video_type is None:
        args.video_type = [
            "video/av1", 
            "video/ffv1", 
            "video/h264", 
            "video/h265", 
            # "video/h265; lossless=true",
            # "video/h266",
        ]

    #
    logging.basicConfig(level=args.log_level)

    #
    for device in args.device:
        print(f"device: {device}")

        with mp_use_device(device, force=True):
            configs = [
                BenchmarkConfig(
                    num_frames=args.num_frames,
                    image_type=video_type,
                    image_resolution=(720, 1280),
                    # image_resolution=(16, 16),
                    enable_cache=args.enable_cache if args.enable_cache is not None else False,
                )
                for video_type in args.video_type
            ]

            for config in configs:
                print(f"benchmarking: {config}")
                benchmark_results = benchmark(config=config)
                print("stats:")
                print(benchmark_results.describe())


if __name__ == "__main__":
    benchmark_cli(sys.argv[1:])
