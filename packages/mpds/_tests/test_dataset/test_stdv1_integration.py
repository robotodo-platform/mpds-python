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


class MPDatasetOracle(Generic[MPFeatureKeyT, MPFeatureDataT]):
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
            # TODO FIXME time should be beginning NOT 0!!!!!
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


@pytest.fixture(
    params=[42]
)
def rng(request):
    seed = request.param
    return numpy.random.default_rng(seed=seed)


@pytest.fixture(
    params=[
        # TODO av1 support
        # TODO FIXME av1 hangs with <64x64
        pytest.param(
            {
                "features": {
                    "sample_image": {
                        "type": "video/ffv1",
                        # FFV1 is intra-only, so this does NOT emulate long-GOP/B-frame
                        # seek overshoot. It only makes the bitstream a bit more complex.
                        "ffmpeg.encoder_name": "ffv1",
                        "ffmpeg.encoder_options": {
                            "coder": "range_tab",
                            "context": "1",
                            "g": "32",
                            # NOTE disable to catch any frame corruption bugs
                            "slicecrc": "0",
                            "slices": "16",
                        },
                        "time_base": "1/24",
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": "1/24",
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": "1/24",
                    },
                },
                # TODO better way to handle this?
                "_testing/check_bitexact": True,
            },
            id="ffv1_json_npy_lossless",
        ),
        pytest.param(
            {
                "features": {
                    "sample_image": {
                        "type": "video/h264",
                        "time_base": "1/24",
                        "ffmpeg.encoder_name": "libx264",
                        "ffmpeg.encoder_options": {
                            "x264-params": (
                                "keyint=60:"
                                "min-keyint=60:"
                                "scenecut=0:"
                                "bframes=16"
                            ),
                        },
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": "1/24",
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": "1/24",
                    },
                },
            },
            id="h264_json_npy_lossy",
        ),
        pytest.param(
            {
                "features": {
                    "sample_image": {
                        "type": "video/h265",
                        "ffmpeg.encoder_name": "libx265",
                        "ffmpeg.encoder_options": {
                            # NOTE seealso https://x265.readthedocs.io/en/stable/cli.html
                            "x265-params": (
                                "keyint=60:"
                                "min-keyint=60:"
                                "scenecut=0:"
                                "bframes=16:"
                                "b-adapt=0"
                            ),
                        },
                        "time_base": "1/24",
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": "1/24",
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": "1/24",
                    },
                },
            },
            id="h265_json_npy_lossy",
        ),
    ]
)
def sample_metadata(request): 
    return request.param


@pytest.fixture(
    params=[
        {"type": "numpy", "size": (16, 16, 1), "dtype": numpy.uint8},
        {"type": "numpy", "size": (16, 16, 3), "dtype": numpy.uint8},
        {"type": "numpy", "size": (16, 16, 1), "dtype": numpy.uint16},
        {"type": "numpy", "size": (16, 16, 3), "dtype": numpy.uint16},
    ]
)
def random_image_generator(
    request: ...,
    rng: numpy.random.Generator,
):
    def impl():
        param = request.param
        while True:
            match param["type"]:
                case "numpy":
                    # TODO range should dep on dtype
                    yield rng.integers(0, 255, size=param["size"], dtype=param["dtype"])
                case _:
                    raise NotImplementedError
                
    return impl()


@pytest.fixture
def random_json_generator(rng: numpy.random.Generator):
    def impl():
        # TODO
        while True:
            yield {"todo": rng.random()}

    return impl()


@pytest.fixture
def random_tensor_generator(rng: numpy.random.Generator):
    def impl():
        # TODO
        while True:
            yield rng.random()

    return impl()


@pytest.fixture(
    params=[100]
)
def num_frames(request):
    return request.param


@pytest.fixture(
    params=[fractions.Fraction(1, 24)]
)
def native_time_base(request):
    return request.param


@pytest.fixture
def sample_datapoints(
    rng: numpy.random.Generator,
    num_frames: int,
    native_time_base: fractions.Fraction,
    random_image_generator: ...,
    random_json_generator: ...,
    random_tensor_generator: ...,
):
    def impl():
        times_n = numpy.sort(
            numpy.unique(
                rng.uniform(low=0, high=num_frames, size=num_frames).astype(int)
            )
        )

        for time_n in times_n:
            time_s = time_n * native_time_base
            data = {
                "sample_image": next(random_image_generator),
                "sample_json": next(random_json_generator),
                "sample_tensor": next(random_tensor_generator),
            }
            yield time_s, data

    return impl()


@pytest.fixture
def sample_dataset_and_oracle(
    sample_metadata: ...,
    sample_datapoints: ...,
):
    dataset_oracle = MPDatasetOracle.create(resource=None, metadata=sample_metadata)

    buffer = io.BytesIO()
    with MPDataset.create(
        buffer,
        metadata=sample_metadata,
    ) as dataset:
        for time_s, data in sample_datapoints:
            dataset.add(
                time=time_s,
                data=data,
            )
            dataset_oracle.add(
                time=time_s,
                data=data,
            )
    dataset = MPDataset.open(buffer)

    return dataset, dataset_oracle


def dataset_assert_data_equal(
    frame_data: ...,
    frame_data_expected: ...,
    are_pixels_lossless: bool = False,
):
    if (
        numpy.asarray(frame_data["sample_image"]).size > 0
        or numpy.asarray(frame_data_expected["sample_image"]).size > 0
    ):
        # TODO FIXME better testing
        # assert (
        #     numpy.corrcoef(
        #         numpy.reshape(frame_data["sample_image"], shape=-1),
        #         numpy.reshape(frame_data_expected["sample_image"], shape=-1),
        #     )[0, 1]
        #     >= 0.5
        # )
        pass
    else:
        numpy.testing.assert_equal(
            frame_data["sample_image"],
            frame_data_expected["sample_image"],
        )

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
    dataset_tester: MPDatasetOracle,
    time: MPTimeLike | None = None,
    duration: MPTimeLike | None = None,
):
    frame_times, frame_data = dataset.get(time=time, duration=duration)
    frame_times_expected, frame_data_expected = dataset_tester.get(
        time=time, duration=duration
    )

    # TODO refactor
    are_pixels_lossless = dataset.metadata.get("_testing/check_bitexact", False)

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
    dataset_tester: MPDatasetOracle,
    time: MPTimeLike | None = None,
    duration: MPTimeLike | None = None,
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

    # TODO refactor
    are_pixels_lossless = dataset.metadata.get("_testing/check_bitexact", False)

    for frame_data, frame_data_expected in zip(frame_datas, frame_datas_expected):
        dataset_assert_data_equal(
            frame_data=frame_data,
            frame_data_expected=frame_data_expected,
            are_pixels_lossless=are_pixels_lossless,
        )


# TODO
class TestMPDatasetIntegration:
    # TODO test time_bases
    # TODO test counts

    def test_duration(
        self, 
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
    ):
        dataset, dataset_oracle = sample_dataset_and_oracle
        assert dataset.duration is not None
        # TODO FIXME dataset_oracle currently cannot return a correct duration due to off-by-one
        assert dataset.duration >= dataset_oracle.duration

    def test_get(
        self, 
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
        num_frames: int,
        native_time_base: fractions.Fraction,
    ):
        dataset, dataset_oracle = sample_dataset_and_oracle

        dataset_assert_get_equal(
            dataset=dataset,
            dataset_tester=dataset_oracle,
        )

        # TODO use both non-rational and rational
        for i in range(num_frames):
            dataset_assert_get_equal(
                dataset=dataset,
                dataset_tester=dataset_oracle,
                time=fractions.Fraction(i, native_time_base),
            )

    def test_items(
        self, 
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
    ):
        dataset, dataset_oracle = sample_dataset_and_oracle

        dataset_assert_items_equal(
            dataset=dataset,
            dataset_tester=dataset_oracle,
        )

    # TODO
    @pytest.mark.parametrize("num_iterations", [100])
    @pytest.mark.parametrize(
        "actions",
        [
            ["get"],
            ["items"],
            ["get", "items"],
            # TODO deprecate?
            # ["cache_enable", "cache_fetch", "cache_evict", "get", "items"],
        ],
    )
    def test_random_access(
        self,
        rng: numpy.random.Generator,
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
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
        dataset, dataset_tester = sample_dataset_and_oracle

        # rng = numpy.random.default_rng(seed=random_seed)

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
            time_base = 1

            dataset = MPDataset.create(
                buffer,
                metadata={
                    "features": {
                        "sample_image": {
                            "type": "video/h265",
                            "time_base": time_base,
                        },
                        "sample_json": {
                            "type": "application/json",
                            "time_base": time_base,
                        },
                        "sample_tensor": {
                            "type": "application/x-npy",
                            "time_base": time_base,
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
