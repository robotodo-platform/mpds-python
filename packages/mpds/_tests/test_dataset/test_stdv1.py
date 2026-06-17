# SPDX-License-Identifier: Apache-2.0

import io
import random
import fractions

import pytest
import numpy
from mpds.dataset import MPDataset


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

    # TODO FIXME not possible with default yuv format
    @pytest.mark.skip(reason="not finalized yet")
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

            for _ in range(1_000):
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
