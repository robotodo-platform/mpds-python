# SPDX-License-Identifier: Apache-2.0

import io
import collections
from typing import Generic, Literal

import pytest
import numpy
import numpy.random
import numpy.testing
from mpds.dataset import MPDataset, MPTimeLike, MPFeatureKeyT, MPFeatureDataT


class MPDatasetTester(Generic[MPFeatureKeyT, MPFeatureDataT]):
    @classmethod
    def create(
        cls,
        resource: ...,
        metadata: ...,
    ):
        return cls(
            _metadata=metadata
        )

    def __init__(self, _metadata: dict):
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

    # TODO this is tricky: off-by-1 interval problem
    @property
    def duration(self):
        return max(self._frames.keys())

    def items(
        self,
        time: MPTimeLike | None = None,
        duration: MPTimeLike | None = None,
    ):
        if time is None:
            time = self._time_curr or 0

        if duration is None:
            duration = float("inf")
    
        frame_times = sorted(self._frames.keys())
        for frame_time in frame_times:
            self._time_curr = frame_time

            if not (time <= frame_time and frame_time < time + duration):
                continue
            
            frames_per_feature = self._frames[frame_time]
            yield frame_time, frames_per_feature
            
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
                frame_time for frame_time in frames_by_feature[feature_key].keys()
            ]
            for feature_key in self.metadata["features"].keys()
        }

        # TODO
        data_result = {
            # TODO use self._handler.load_many instead
            feature_key: [frame for frame in frames_by_feature[feature_key].values()]
            for feature_key in self.metadata["features"].keys()
        }

        return time_result, data_result


# TODO parametrize
@pytest.fixture
def dataset_and_tester():
    metadata = {
        "features": {
            "sample_image": {
                # TODO paramize
                "type": "video/ffv1",
                # "type": "video/h264",
                # "type": "video/h265",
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

    with MPDataset.create(
        buffer,
        # TODO
        # time_base=...,
        compression=0,
        metadata=metadata,
    ) as dataset:
        # TODO param
        rng = numpy.random.default_rng(seed=42)

        # TODO paramize time base
        times_s = numpy.sort(numpy.unique(rng.uniform(low=0, high=100, size=100).astype(int)))
        
        for time_s in times_s:
            data = {
                "sample_image": numpy.full((16, 16, 3), time_s % 255, dtype=numpy.uint8),
                "sample_json": {"count": int(time_s)},
                "sample_tensor": time_s,
            }
            dataset.add(
                time=time_s,
                data=data, 
            )
            dataset_tester.add(
                time=time_s,
                data=data,
            )

    return MPDataset.open(buffer), dataset_tester
    

# TODO
class TestMPDatasetRef:
    def test_duration(self, dataset_and_tester: tuple[MPDataset, MPDatasetTester]):
        dataset, dataset_tester = dataset_and_tester
        # TODO dataset_tester currently cannot return a correct duration due to off-by-one
        # assert dataset.duration == dataset_tester.duration
        ...

    def test_get(self, dataset_and_tester: tuple[MPDataset, MPDatasetTester]):
        dataset, dataset_tester = dataset_and_tester
        numpy.testing.assert_equal(
            actual=dataset.get(),
            desired=dataset_tester.get(),
        )

    def test_items(self, dataset_and_tester: tuple[MPDataset, MPDatasetTester]):
        dataset, dataset_tester = dataset_and_tester
        numpy.testing.assert_equal(
            actual=list(dataset.items()),
            desired=list(dataset_tester.items()),
        )

    @pytest.mark.parametrize("random_seed", [42])
    @pytest.mark.parametrize("num_iterations", [100])
    @pytest.mark.parametrize("actions", [
        ["get", "items"],
        ["cache_enable", "cache_fetch", "cache_evict", "get", "items"],
    ])
    def test_random_access(
        self, 
        dataset_and_tester: tuple[MPDataset, MPDatasetTester], 
        random_seed: int,
        num_iterations: int,
        actions: list[Literal["cache_enable", "cache_disable", "cache_fetch", "cache_evict", "get", "items"]],
    ):
        dataset, dataset_tester = dataset_and_tester

        # TODO
        rng = numpy.random.default_rng(seed=random_seed)

        for _ in range(num_iterations):
            for action in actions:
                match action:
                    case "cache_enable":
                        dataset.cache.enabled = True
                    case "cache_disable":
                        dataset.cache.enabled = False
                    case "cache_fetch":
                        time_prefetch = rng.uniform(low=0, high=dataset_tester.duration)
                        duration_prefetch = rng.uniform(low=0, high=dataset_tester.duration)
                        dataset.cache.fetch(time=time_prefetch, duration=duration_prefetch)
                    case "cache_evict":
                        time_evict = rng.uniform(low=0, high=dataset_tester.duration)
                        duration_evict = rng.uniform(low=0, high=dataset_tester.duration)
                        dataset.cache.evict(time=time_evict, duration=duration_evict)            
                    case "get":
                        time = rng.uniform(low=0, high=dataset_tester.duration)
                        duration = rng.uniform(low=0, high=dataset_tester.duration)
                        numpy.testing.assert_equal(
                            actual=dataset.get(time=time, duration=duration),
                            desired=dataset_tester.get(time=time, duration=duration),
                            err_msg=f"{time=} {duration=}",
                        )
                    case "items":
                        time = rng.uniform(low=0, high=dataset_tester.duration)
                        duration = rng.uniform(low=0, high=dataset_tester.duration)
                        numpy.testing.assert_equal(
                            actual=list(dataset.items(time=time, duration=duration)),
                            desired=list(dataset_tester.items(time=time, duration=duration)),
                            err_msg=f"{time=} {duration=}",
                        )
