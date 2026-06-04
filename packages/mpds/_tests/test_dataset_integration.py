# SPDX-License-Identifier: Apache-2.0

import gc
import io
import collections
import fractions
import weakref
import dataclasses
from typing import Any, Callable, Generic, Literal, NamedTuple

import pytest
import numpy
import numpy.random
import numpy.testing
from mpds.dataset import MPDataset, MPTimeLike, MPFeatureKeyT, MPFeatureDataT
from mpds._utils.interval import Interval


class MPDatasetTester(Generic[MPFeatureKeyT, MPFeatureDataT]):
    @classmethod
    def create(
        cls,
        resource: Any,
        metadata: dict,
    ):
        return cls(_resource=resource, _metadata=metadata)

    def __init__(self, _resource: Any, _metadata: dict):
        self._resource = _resource
        self._metadata = _metadata
        self._frames = dict[MPTimeLike, dict[MPFeatureKeyT, MPFeatureDataT]]()
        self._time_curr = None

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        time: MPTimeLike | None = None,
    ):
        if time is None:
            # TODO
            raise NotImplementedError

        frame_data = self._frames.setdefault(time, dict())
        frame_data.update(data)

    @property
    def metadata(self):
        return self._metadata

    # TODO FIXME this is tricky: off-by-1 interval problem
    @property
    def duration(self):
        return max(self._frames.keys())

    def _iter_frame_intervals(self):
        frame_times = sorted(self._frames.keys())
        n = len(frame_times)

        for i, frame_begin in enumerate(frame_times):
            frame_interval: Interval
            if i + 1 < n:
                frame_end = frame_times[i + 1]
                frame_interval = Interval(frame_begin, frame_end, inclusive=(True, False))
            else:
                frame_interval = Interval(frame_begin, frame_begin, inclusive=(True, True))
            yield frame_interval, self._frames[frame_begin]

    def items(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        if time is None:
            time = self._time_curr if self._time_curr is not None else 0

        if duration is None:
            duration = float("+inf")

        frame_interval_target = Interval(time, time + duration, inclusive=(True, False))

        for frame_interval, frames_per_feature in self._iter_frame_intervals():
            self._time_curr = frame_interval.begin

            if not frame_interval_target.intersects(frame_interval):
                continue
            yield frame_interval.begin, frames_per_feature

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        frames_by_feature = collections.defaultdict(dict)
        feature_keys = set()

        for frame_time, frames_per_feature in self.items(
            time=time,
            duration=duration,
        ):
            for feature_key, frame in frames_per_feature.items():
                feature_keys.add(feature_key)
                frames_by_feature[feature_key][frame_time] = frame

        time_result = {
            feature_key: [
                frame_time
                for frame_time in frames_by_feature[feature_key].keys()
            ]
            for feature_key in self.metadata["features"].keys()
        }

        # TODO
        data_result = {
            # TODO use self._handler.load_many instead
            feature_key: [
                frame for frame in frames_by_feature[feature_key].values()
            ]
            for feature_key in self.metadata["features"].keys()
        }

        return time_result, data_result


# TODO
def _generate_images_curated():
    import av.datasets

    content = av.datasets.curated(
        "pexels/time-lapse-video-of-night-sky-857195.mp4"
    )
    while True:
        with av.open(content) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                yield frame.to_image()


def _generate_images_random(rng: ..., resolution: ... = (16, 16)):
    while True:
        # TODO FIXME av1 hangs with <64x64
        yield rng.integers(0, 255, size=(*resolution, 3), dtype=numpy.uint8)



class DatasetFixtureParams(NamedTuple):
    num_frames: int
    time_base: int | fractions.Fraction
    image_type: str
    is_lossless: bool
    seed: int


class DatasetFixture(NamedTuple):
    dataset: MPDataset
    dataset_tester: MPDatasetTester
    params: DatasetFixtureParams


# TODO parametrize
@pytest.fixture(
    params=[
        # TODO FIXME av1 hangs with <64x64
        # DatasetFixtureParams(
        #     num_frames=100,
        #     time_base=fractions.Fraction(1, 24),
        #     image_type="video/av1",
        #     # TODO
        #     # image_resolution=(128, 128),
        #     is_lossless=False,
        #     seed=0,
        # ),
        DatasetFixtureParams(
            num_frames=100,
            time_base=fractions.Fraction(1, 24),
            image_type="video/ffv1",
            # TODO FIXME not possible with default yuv format
            # is_lossless=True,
            is_lossless=False,
            seed=0,
        ),
        DatasetFixtureParams(
            num_frames=100,
            time_base=fractions.Fraction(1, 24),
            image_type="video/h264",
            is_lossless=False,
            seed=0,
        ),
        DatasetFixtureParams(
            num_frames=100,
            time_base=fractions.Fraction(1, 24),
            image_type="video/h265",
            is_lossless=False,
            seed=0,
        ),
        DatasetFixtureParams(
            num_frames=100,
            time_base=fractions.Fraction(1, 24),
            image_type="video/h265; lossless=true",
            # TODO FIXME not possible with default yuv format
            # is_lossless=True,
            is_lossless=False,
            seed=0,
        ),
    ],
)
def dataset_and_tester(request):
    params: DatasetFixtureParams = request.param

    metadata = {
        "features": {
            "sample_image": {
                "type": params.image_type,
            },
            "sample_image1": {
                "type": params.image_type,
            },
            "sample_json": {
                "type": "application/json",
            },
            "sample_tensor": {
                "type": "application/x-npy",
            },
        }
    }

    dataset_tester = MPDatasetTester.create(resource=None, metadata=metadata)

    buffer = io.BytesIO()

    # NOTE "trickify" the encoded data
    def _codec_overrides(container, codec, options):
        options = dict(options or {})

        match codec:
            case "ffv1":
                # FFV1 is intra-only, so this does NOT emulate long-GOP/B-frame
                # seek overshoot. It only makes the bitstream a bit more complex.
                return "ffv1", {
                    "coder": "range_tab",
                    "context": "1",
                    "g": "32",
                    # NOTE disable to catch any frame corruption bugs
                    "slicecrc": "0",
                    "slices": "16",
                    **options,
                }

            case "h264":
                return "libx264", {
                    **options,
                    "x264-params": (
                        "keyint=60:"
                        "min-keyint=60:"
                        "scenecut=0:"
                        "bframes=16:"
                        f"""{options.get("x264-params", "")}"""
                    ),
                }

            case "hevc":
                return "libx265", {
                    **options,
                    # NOTE seealso https://x265.readthedocs.io/en/stable/cli.html
                    "x265-params": (
                        "keyint=60:"
                        "min-keyint=60:"
                        "scenecut=0:"
                        "bframes=16:"
                        "b-adapt=0:"
                        f"""{options.get("x265-params", "")}"""
                    ),
                }

        return codec, options

    with MPDataset.create(
        buffer,
        # TODO
        time_base=params.time_base,
        metadata=metadata,
        _codec_overrides=_codec_overrides,
    ) as dataset:
        rng = numpy.random.default_rng(seed=params.seed)

        times_n = numpy.sort(
            numpy.unique(
                rng.uniform(low=0, high=params.num_frames, size=params.num_frames).astype(int)
            )
        )

        # TODO necesito?
        # image_generator = _generate_images_curated()
        image_generator = _generate_images_random(rng=rng)

        for time_n in times_n:
            time_s = time_n * params.time_base
            data = {
                "sample_image": next(image_generator),
                "sample_image1": next(image_generator),
                "sample_json": {"count": int(time_n)},
                "sample_tensor": numpy.asarray(int(time_n), dtype=numpy.int32),
            }
            dataset.add(
                time=time_s,
                data=data,
            )
            dataset_tester.add(
                time=time_s,
                data=data,
            )

    return DatasetFixture(
        dataset=MPDataset.open(buffer),
        dataset_tester=dataset_tester,
        params=params,
    )


def dataset_assert_data_equal(
    frame_data: ...,
    frame_data_expected: ...,
    are_pixels_lossless: bool = False,
):
    # TODO FIXME not possible with yuv format!!!!!
    # if (
    #     numpy.asarray(frame_data["sample_image"]).size > 0
    #     or numpy.asarray(frame_data_expected["sample_image"]).size > 0
    # ):
    #     assert (
    #         numpy.corrcoef(
    #             numpy.reshape(frame_data["sample_image"], shape=-1),
    #             numpy.reshape(frame_data_expected["sample_image"], shape=-1),
    #         )[0, 1]
    #         >= 0.5
    #     )
    # else:
    #     numpy.testing.assert_equal(
    #         frame_data["sample_image"],
    #         frame_data_expected["sample_image"],
    #     )

    if are_pixels_lossless:
        numpy.testing.assert_equal(
            frame_data["sample_image"],
            frame_data_expected["sample_image"],
        )

    numpy.testing.assert_equal(
        frame_data["sample_json"],
        frame_data_expected["sample_json"],
    )

    numpy.testing.assert_equal(
        frame_data["sample_tensor"],
        frame_data_expected["sample_tensor"],
    )


def dataset_assert_get_equal(
    dataset: MPDataset,
    dataset_tester: MPDatasetTester,
    time: MPTimeLike | None = None,
    duration: MPTimeLike | None = None,
    are_pixels_lossless: bool = False,
):
    frame_times, frame_data = dataset.get(time=time, duration=duration)
    frame_times_expected, frame_data_expected = dataset_tester.get(
        time=time, duration=duration
    )

    # TODO
    # numpy.testing.assert_equal(
    #     actual=frame_times,
    #     desired=frame_times_expected,
    #     # err_msg=f"{time=} {duration=}",
    #     verbose=True,
    # )
    assert frame_times == frame_times_expected

    dataset_assert_data_equal(
        frame_data=frame_data,
        frame_data_expected=frame_data_expected,
        are_pixels_lossless=are_pixels_lossless,
    )


def dataset_assert_items_equal(
    dataset: MPDataset,
    dataset_tester: MPDatasetTester,
    time: MPTimeLike | None = None,
    duration: MPTimeLike | None = None,
    are_pixels_lossless: bool = False,
):
    frame_times = []
    frame_times_expected = []

    frame_datas = []
    frame_datas_expected = []

    for dataset_item, dataset_tester_item in zip(
        dataset.items(time=time, duration=duration),
        dataset_tester.items(time=time, duration=duration),
        # strict=True,
    ):
        frame_time, frame_data = dataset_item
        frame_time_expected, frame_data_expected = dataset_tester_item

        frame_times.append(frame_time)
        frame_times_expected.append(frame_time_expected)

        frame_datas.append(frame_data)
        frame_datas_expected.append(frame_data_expected)

        # numpy.testing.assert_equal(
        #     actual=frame_times,
        #     desired=frame_times_expected,
        # )

    assert frame_times == frame_times_expected

    for frame_data, frame_data_expected in zip(frame_datas, frame_datas_expected):
        dataset_assert_data_equal(
            frame_data=frame_data,
            frame_data_expected=frame_data_expected,
            are_pixels_lossless=are_pixels_lossless,
        )


# TODO
class TestMPDatasetRef:
    # TODO test time_bases
    # TODO test counts

    def test_duration(self, dataset_and_tester: DatasetFixture):
        dataset, dataset_tester, _ = dataset_and_tester
        assert dataset.duration is not None
        # TODO dataset_tester currently cannot return a correct duration due to off-by-one
        assert dataset.duration >= dataset_tester.duration

    def test_get(self, dataset_and_tester: DatasetFixture):
        dataset, dataset_tester, params = dataset_and_tester

        dataset_assert_get_equal(
            dataset=dataset,
            dataset_tester=dataset_tester,
            are_pixels_lossless=params.is_lossless,
        )

        # TODO use both non-rational and rational
        for i in range(params.num_frames):
            dataset_assert_get_equal(
                dataset=dataset,
                dataset_tester=dataset_tester,
                time=fractions.Fraction(i, params.time_base),
                are_pixels_lossless=params.is_lossless,
            )

            dataset_assert_get_equal(
                dataset=dataset,
                dataset_tester=dataset_tester,
                time=i / params.time_base,
                are_pixels_lossless=params.is_lossless,
            )

    def test_items(self, dataset_and_tester: DatasetFixture):
        dataset, dataset_tester, params = dataset_and_tester

        dataset_assert_items_equal(
            dataset=dataset,
            dataset_tester=dataset_tester,
            are_pixels_lossless=params.is_lossless,
        )

    # TODO
    @pytest.mark.parametrize("random_seed", [0, 42])
    @pytest.mark.parametrize("num_iterations", [100])
    @pytest.mark.parametrize(
        "actions",
        [
            ["get"],
            ["items"],
            ["get", "items"],
            ["cache_enable", "cache_fetch", "cache_evict", "get", "items"],
        ],
    )
    def test_random_access(
        self,
        dataset_and_tester: DatasetFixture,
        random_seed: int,
        num_iterations: int,
        actions: list[
            Literal[
                "cache_enable",
                "cache_disable",
                "cache_fetch",
                "cache_evict",
                "get",
                "items",
            ]
        ],
    ):
        dataset, dataset_tester, params = dataset_and_tester

        rng = numpy.random.default_rng(seed=random_seed)

        for _ in range(num_iterations):
            for action in actions:
                match action:
                    case "cache_enable":
                        dataset.cache.enabled = True

                    case "cache_disable":
                        dataset.cache.enabled = False

                    case "cache_fetch":
                        time_prefetch = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        duration_prefetch = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        dataset.cache.fetch(
                            time=time_prefetch, duration=duration_prefetch
                        )

                    case "cache_evict":
                        time_evict = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        duration_evict = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        dataset.cache.evict(
                            time=time_evict, duration=duration_evict
                        )

                    case "get":
                        time = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        # time = rng.uniform(low=-10, high=float(dataset_tester.duration) + 10)
                        duration = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )

                        dataset_assert_get_equal(
                            dataset=dataset,
                            dataset_tester=dataset_tester,
                            time=time,
                            duration=duration,
                            are_pixels_lossless=params.is_lossless,
                        )

                    case "items":
                        time = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )
                        # time = rng.uniform(low=-10, high=float(dataset_tester.duration) + 10)
                        duration = rng.uniform(
                            low=0, high=float(dataset_tester.duration)
                        )

                        dataset_assert_items_equal(
                            dataset=dataset,
                            dataset_tester=dataset_tester,
                            time=time,
                            duration=duration,
                            are_pixels_lossless=params.is_lossless,
                        )


def _assert_gc_collected(obj_factory: Callable[[], object]):
    obj = obj_factory()
    ref = weakref.ref(obj)
    del obj
    gc.collect()
    assert ref() is None


@pytest.mark.limit_leaks("1 MB")
def test_mpdataset_memory():
    for _ in range(10):
        buffer = io.BytesIO()

        @_assert_gc_collected
        def _():
            time_base = fractions.Fraction(1, 1)

            dataset = MPDataset.create(
                buffer,
                time_base=time_base,
                metadata={
                    "features": {
                        "sample_image": {
                            "type": "video/h265",
                        },
                        "sample_json": {
                            "type": "application/json",
                        },
                        "sample_tensor": {
                            "type": "application/x-npy",
                        },
                    }
                },
            )
            for i in range(100):
                dataset.add(
                    time=i * time_base,
                    data={
                        "sample_image": numpy.empty(
                            (16, 16, 3), dtype=numpy.uint8
                        ),
                        "sample_json": {"somekey": 10},
                        "sample_tensor": numpy.empty((1,)),
                    },
                )

            dataset.close()

            return dataset

        @_assert_gc_collected
        def _():
            dataset = MPDataset.open(buffer)
            for _ in dataset.items():
                pass
            return dataset

    # TODO
    gc.collect()
