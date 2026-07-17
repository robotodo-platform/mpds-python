# SPDX-License-Identifier: Apache-2.0

import gc
import io
import collections
import fractions
import random
import weakref
import dataclasses
import heapq
import itertools
from typing import Any, Callable, Generic, Iterable, Iterator, Literal, NamedTuple

import pytest
import numpy
import numpy.random
import numpy.testing
import more_itertools
from mpds.dataset.base import MPMetadata
from mpds.errors import MPUnsupportedOperationError
from mpds.dataset import MPDataset, MPTimeLike, MPFeatureKeyT, MPFeatureDataT
from mpds._utils.interval import Interval


@pytest.mark.xfail(raises=MPUnsupportedOperationError)
class TestMPDataset:
    @pytest.fixture
    def dataset(self):
        buffer = io.BytesIO()
        # TODO
        time_base = fractions.Fraction(1, 10)

        with MPDataset.create(
            buffer,
            metadata={
                "features": {
                    "sample_image": {
                        "type": "video/ffv1",
                        "time_base": str(time_base),
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": str(time_base),
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": str(time_base),
                    },
                }
            },
        ) as dataset:
            yield dataset
    
    @pytest.fixture
    def datapoint(self):
        return {
            "sample_image": numpy.empty(
                (2, 2, 3), 
                dtype=numpy.uint8,
            ),
            "sample_json": "sample",
            "sample_tensor": numpy.asarray("sample"),
        }

    # TODO FIXME
    @pytest.mark.skip(reason="not finalized yet")
    def test_add_duplicate(self, dataset: MPDataset, datapoint: dict):
        # TODO ensure error??
        with dataset:
            dataset.add(
                time=0,
                data=datapoint,
            )
            dataset.add(
                time=0,
                data=datapoint,
            )

    # TODO FIXME
    @pytest.mark.skip(reason="not finalized yet")
    def test_add_out_of_order(self, dataset: MPDataset, datapoint: dict):
        with dataset:
            dataset.add(
                time=10,
                data=datapoint,
            )
            dataset.add(
                time=0,
                data=datapoint,
            )

    def test_add_missing(self, dataset: MPDataset, datapoint: dict):
        with dataset:
            dataset.add(
                time=0,
                data={
                    "sample_json": datapoint["sample_json"],
                },
            )
            dataset.add(
                time=1,
                data=datapoint,
            )

    def test_add_inaccurate(self, dataset: MPDataset, datapoint: dict):
        with pytest.warns():
            with dataset:
                dataset.add(
                    time=fractions.Fraction(1, 3),
                    data=datapoint,
                )

    def test_add_extra(self, dataset: MPDataset, datapoint: dict):
        with dataset:
            with pytest.raises(Exception):
                dataset.add(
                    time=0,
                    data={
                        **datapoint,
                        "todo": ...,
                    },
                )

    def test_create_open(self):
        buffer = io.BytesIO()

        # TODO
        time_base = fractions.Fraction(1, 10)
        times_s = list(range(10))

        with MPDataset.create(
            buffer,
            metadata={
                "features": {
                    "sample_image": {
                        "type": "video/ffv1",
                        "time_base": str(time_base),
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": str(time_base),
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": str(time_base),
                    },
                }
            },
        ) as dataset:
            items = list()

            for time_s in sorted(times_s):
                items.append(
                    (
                        time_s,
                        {
                            "sample_image": numpy.full(
                                (2, 2, 3), time_s % 255, dtype=numpy.uint8
                            ),
                            "sample_json": {"count": time_s},
                            "sample_tensor": time_s,
                        },
                    )
                )

                use_partial_data = True
                if use_partial_data:
                    items.append(
                        (
                            time_s + 0.5,
                            {
                                "sample_image": numpy.full(
                                    (2, 2, 3), time_s % 255, dtype=numpy.uint8
                                ),
                            },
                        )
                    )

            for time, data in items:
                dataset.add(
                    time=time,
                    data=data,
                )

            # TODO
            # assert min(dataset.time_bases.values()) == time_base

        with MPDataset.open(buffer) as dataset:
            assert min(dataset.time_bases.values()) == time_base
            # TODO
            # for _, time_base_actual in dataset.time_bases.items():
            #     assert time_base == time_base_actual

            for _ in range(10):
                random.shuffle(times_s)

                for time_s in times_s:
                    # TODO randomize durations
                    time, data = dataset.get(time=time_s, duration=0.5)

                    assert time["sample_image"] == [time_s]
                    assert time["sample_json"] == [time_s]
                    assert time["sample_tensor"] == [time_s]

                    [image_data] = data["sample_image"]
                    [json_data] = data["sample_json"]
                    [tensor_data] = data["sample_tensor"]

                    numpy.testing.assert_allclose(
                        actual=numpy.asarray(image_data),
                        desired=time_s % 255,
                    )

                    numpy.testing.assert_equal(
                        actual=json_data["count"],
                        desired=time_s,
                    )

                    numpy.testing.assert_equal(
                        actual=tensor_data,
                        desired=time_s,
                    )

            # TODO random duration
            data_times, _ = dataset.get(time=time_s, duration=20)
            assert data_times["sample_image"] == sorted(
                data_times["sample_image"]
            )

            # TODO
            numpy.testing.assert_equal(
                actual=list(dataset.items(time=0.0)),
                desired=items,
            )

    @pytest.mark.parametrize(
        "feature_type", 
        [
            "some-unknown-mime-type",
            "some-unknown-mime-type; some-unknown-param=1",
            "video/*; some-unknown-param=1",
            "video/av1; some-unknown-param=1",
            "video/ffv1; some-unknown-param=1",
            "video/h264; some-unknown-param=1",
            "video/h265; some-unknown-param=1",
            "application/json; some-unknown-param=1",
            "application/x-npy; some-unknown-param=1",
        ]
    )
    def test_create_invalid_feature_type(self, feature_type: str):
        buffer = io.BytesIO()

        # TODO enforce a more granular exception??
        with pytest.raises(Exception):
            with MPDataset.create(
                buffer,
                metadata={
                    "features": {
                        "sample": {
                            "type": feature_type,
                        },
                    }
                },
            ):
                pass

    def test_create_open_invalid_features(self):
        buffer = io.BytesIO()

        with MPDataset.create(
            buffer,
            metadata={
                "features": {
                    "sample_json": {
                        "type": "application/json",
                        "time_base": 1,
                    },
                }
            },
        ) as dataset:
            with pytest.raises(Exception):
                dataset.add(
                    time=1,
                    data={
                        "sample_json": {"count": 1},
                        "sample_?": "invalid something",
                    },
                )

            dataset.add(
                time=10,
                data={
                    "sample_json": {"count": 10},
                },
            )

        with MPDataset.open(buffer) as dataset:
            _, data_items = dataset.get(time=0, duration=1)
            assert len(data_items["sample_json"]) == 0
            assert "sample_?" not in data_items

    def test_create_open_missing_features(self):
        buffer = io.BytesIO()

        with MPDataset.create(
            buffer,
            metadata={
                "features": {
                    "sample_image": {
                        "type": "video/ffv1",
                        "time_base": 1,
                    },
                    "sample_json": {
                        "type": "application/json",
                        "time_base": 1,
                    },
                    "sample_tensor": {
                        "type": "application/x-npy",
                        "time_base": 1,
                    },
                }
            },
        ) as dataset:
            dataset.add(
                time=1,
                data={
                    "sample_image": numpy.empty((16, 16, 3), dtype=numpy.uint8),
                    "sample_json": {"count": 1},
                },
            )

        with MPDataset.open(buffer) as dataset:
            _, data_items = dataset.get(time=0, duration=1, inclusive=(True, True))
            assert "sample_image" in data_items
            assert "sample_json" in data_items

    def test_create_open_custom_metadata(self):
        buffer = io.BytesIO()

        metadata = {
            "features": {
                "sample_image": {
                    "type": "video/ffv1",
                },
            },
            "user_data0": "ok",
        }

        with MPDataset.create(
            buffer,
            metadata=metadata,
        ) as dataset:
            assert dataset.metadata["user_data0"] == metadata["user_data0"]
            dataset.add(
                time=1,
                data={
                    "sample_image": numpy.empty((16, 16, 3), dtype=numpy.uint8),
                },
            )

        with MPDataset.open(buffer) as dataset:
            assert dataset.metadata["user_data0"] == metadata["user_data0"]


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
        self._frames: dict[
            MPFeatureKeyT,
            dict[MPTimeLike, MPFeatureDataT],
        ] = {
            feature_key: {}
            for feature_key in self._metadata["features"].keys()
        }
        self._time_curr = None

    def add(
        self,
        data: dict[MPFeatureKeyT, MPFeatureDataT],
        time: MPTimeLike | None = None,
    ):
        if time is None:
            # TODO
            raise NotImplementedError

        for feature_key, frame in data.items():
            self._frames[feature_key][time] = frame

    @property
    def metadata(self):
        return self._metadata

    # TODO FIXME this is tricky: off-by-1 interval problem
    @property
    def duration(self):
        return max(
            frame_time
            for frames_per_feature in self._frames.values()
            for frame_time in frames_per_feature.keys()
        )

    def _iter_frame_intervals(self, feature_key: MPFeatureKeyT):
        frames_per_feature = self._frames[feature_key]
        frame_times = sorted(frames_per_feature.keys())
        n = len(frame_times)

        for i, frame_begin in enumerate(frame_times):
            frame_interval: Interval

            if i + 1 < n:
                frame_end = frame_times[i + 1]
                frame_interval = Interval(frame_begin, frame_end, inclusive=(True, False))
            else:
                # TODO FIXME use actual interval!!!!!!!
                _frame_duration = fractions.Fraction(self._metadata["features"][feature_key]["time_base"])
                frame_interval = Interval(frame_begin, frame_begin + _frame_duration, inclusive=(True, False))

            yield frame_interval, frames_per_feature[frame_begin]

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

        frames_by_time = collections.defaultdict(dict)

        for feature_key in self.metadata["features"].keys():
            for frame_interval, frame in self._iter_frame_intervals(feature_key):
                if not frame_interval_target.intersects(frame_interval):
                    continue

                frames_by_time[frame_interval.begin][feature_key] = frame

        for frame_time in sorted(frames_by_time.keys()):
            self._time_curr = frame_time
            yield frame_time, frames_by_time[frame_time]

    def get(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        frames_by_feature: dict[
            MPFeatureKeyT,
            dict[MPTimeLike, MPFeatureDataT],
        ] = {
            feature_key: {}
            for feature_key in self.metadata["features"].keys()
        }

        for frame_time, frames_per_feature in self.items(
            time=time,
            duration=duration,
        ):
            for feature_key, frame in frames_per_feature.items():
                frames_by_feature[feature_key][frame_time] = frame

        time_result = {
            feature_key: list(frames_by_feature[feature_key].keys())
            for feature_key in self.metadata["features"].keys()
        }

        data_result = {
            # TODO use self._handler.load_many instead
            feature_key: list(frames_by_feature[feature_key].values())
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
                "_testing.check_bitexact": True,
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
def sample_metadata(request: pytest.FixtureRequest) -> MPMetadata:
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
                    # yield numpy.full(
                    #     param["size"],
                    #     fill_value=rng.integers(0, 255, dtype=param["dtype"]),
                    #     dtype=param["dtype"],
                    # )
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
    params=[(1, 100)]
)
def num_frames_range(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(
    params=[
        "dense_cfr",
        "sparse_cfr",
        # TODO FIXME WILL NOT PASS. UPSTREAM FIX UNDERWAY: https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23670
        # "sparse_vfr",
    ]
)
def timestamp_mode(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def sample_datapoints(
    rng: numpy.random.Generator,
    timestamp_mode: str,
    num_frames_range: tuple[int, int],
    sample_metadata: MPMetadata,
    random_image_generator: Iterator[Any],
    random_json_generator: Iterator[Any],
    random_tensor_generator: Iterator[Any],
):
    def random_times(time_base: fractions.Fraction):   
        _num_frames = rng.integers(*num_frames_range, dtype=int)
        _i_start = rng.integers(1, 100, dtype=int)

        match timestamp_mode:
            case "dense_cfr":
                _i = _i_start
                for _ in range(_num_frames):
                    yield _i * time_base
                    _i += 1             

            case "sparse_cfr":
                _i_interval = rng.integers(1, 100, dtype=int)
                _i = _i_start
                for _ in range(_num_frames):
                    yield _i * time_base
                    _i += _i_interval

            case "sparse_vfr":
                _i = _i_start
                for _ in range(_num_frames):
                    yield _i * time_base
                    _i += rng.integers(1, 100, dtype=int)

            case _unknown:
                raise ValueError(_unknown)

    def image_datapoints():
        for timestamp in random_times(fractions.Fraction(sample_metadata["features"]["sample_image"]["time_base"])):
            data = next(random_image_generator)
            yield timestamp, {"sample_image": data}

    def json_datapoints():
        for timestamp in random_times(fractions.Fraction(sample_metadata["features"]["sample_json"]["time_base"])):
            data = next(random_json_generator)
            yield timestamp, {"sample_json": data}

    def tensor_datapoints():
        for timestamp in random_times(fractions.Fraction(sample_metadata["features"]["sample_tensor"]["time_base"])):
            data = next(random_tensor_generator)
            yield timestamp, {"sample_tensor": data}

    def impl():
        for timestamp, data in more_itertools.interleave_longest(
            image_datapoints(),
            json_datapoints(),
            tensor_datapoints(),
        ):
            yield timestamp, data

    return impl()


@pytest.fixture
def sample_dataset_and_oracle(
    sample_metadata: MPMetadata,
    sample_datapoints: Iterable[tuple[fractions.Fraction, dict[str, Any]]],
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
    if "sample_image" in frame_data_expected:
        assert "sample_image" in frame_data

        if (
            numpy.asarray(frame_data["sample_image"]).size > 0
            or numpy.asarray(frame_data_expected["sample_image"]).size > 0
        ):
            assert (
                numpy.corrcoef(
                    numpy.reshape(frame_data["sample_image"], shape=-1),
                    numpy.reshape(frame_data_expected["sample_image"], shape=-1),
                )[0, 1]
                >= 0.5
            )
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

    if "sample_json" in frame_data_expected:
        assert "sample_json" in frame_data

        numpy.testing.assert_equal(
            frame_data["sample_json"],
            frame_data_expected["sample_json"],
        )

    if "sample_tensor" in frame_data_expected:
        assert "sample_tensor" in frame_data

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
    are_pixels_lossless = dataset.metadata.get("_testing.check_bitexact", False)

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
    are_pixels_lossless = dataset.metadata.get("_testing.check_bitexact", False)

    for frame_data, frame_data_expected in zip(frame_datas, frame_datas_expected):
        dataset_assert_data_equal(
            frame_data=frame_data,
            frame_data_expected=frame_data_expected,
            are_pixels_lossless=are_pixels_lossless,
        )


@pytest.mark.xfail(raises=MPUnsupportedOperationError)
class TestMPDatasetIntegration:
    # TODO test time_bases
    # TODO test counts

    # TODO FIXME WILL NOT PASS. UPSTREAM FIX UNDERWAY: https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23670
    @pytest.mark.skip(reason="WILL NOT PASS. UPSTREAM FIX UNDERWAY: https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/23670")
    def test_duration(
        self, 
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
    ):
        dataset, dataset_oracle = sample_dataset_and_oracle
        assert dataset.duration is not None
        # TODO FIXME dataset_oracle currently cannot return a correct duration due to off-by-one
        assert dataset.duration >= dataset_oracle.duration

    # def test_get(
    #     self, 
    #     sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
    #     num_frames_range: tuple[int, int],
    #     native_time_base: fractions.Fraction,
    # ):
    #     dataset, dataset_oracle = sample_dataset_and_oracle

    #     dataset_assert_get_equal(
    #         dataset=dataset,
    #         dataset_tester=dataset_oracle,
    #     )

    #     # TODO use both non-rational and rational
    #     for i in range(*num_frames_range):
    #         dataset_assert_get_equal(
    #             dataset=dataset,
    #             dataset_tester=dataset_oracle,
    #             time=fractions.Fraction(i, native_time_base),
    #         )

    # def test_items(
    #     self, 
    #     sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
    # ):
    #     dataset, dataset_oracle = sample_dataset_and_oracle

    #     dataset_assert_items_equal(
    #         dataset=dataset,
    #         dataset_tester=dataset_oracle,
    #     )

    # TODO
    @pytest.mark.parametrize("num_iterations", [100])
    @pytest.mark.parametrize(
        "actions",
        [
            ["get"],
            ["items"],
            # ["get", "items"],
            # TODO deprecate?
            # ["cache_enable", "cache_fetch", "cache_evict", "get", "items"],
        ],
    )
    def test_random_access(
        self,
        sample_dataset_and_oracle: tuple[MPDataset, MPDatasetOracle],
        rng: numpy.random.Generator,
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
    if ref() is not None:
        pytest.fail(f"Object {ref()} was not garbage collected, referrers: {gc.get_referrers(ref())}")


@pytest.mark.skip(reason="not finalized yet - dataset.close does not wait for background threads to finish, so memory leak is expected right now")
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
