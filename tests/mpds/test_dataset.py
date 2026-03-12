# SPDX-License-Identifier: Apache-2.0

import io
import random

import numpy
from mpds.dataset import MPDataset


class TestMPDataset:
    def test_todo(self):
        buffer = io.BytesIO()

        with MPDataset.create(
            buffer,
            metadata={
                "features": {
                    "sample_image": {
                        "type": "video/ffv1",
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
            items = list()

            for time_s in range(10):
                items.append((
                    time_s,
                    {
                        "sample_image": numpy.full((2, 2, 3), time_s % 255, dtype=numpy.uint8),
                        "sample_json": {"count": time_s},
                        "sample_tensor": time_s,
                    }, 
                ))

                use_partial_data = True
                if use_partial_data:
                    items.append((
                        time_s + .5,
                        {
                            "sample_image": numpy.full((2, 2, 3), time_s % 255, dtype=numpy.uint8),
                        }, 
                    ))

            for time, data in items:
                dataset.add(
                    time=time,
                    data=data, 
                )

        with MPDataset.open(buffer) as dataset:
            times_s = list(range(10))

            for _ in range(1_000):
                random.shuffle(times_s)

                for time_s in times_s:
                    # TODO randomize durations
                    data, time = dataset.get(time=time_s, duration=.5)

                    [image_time] = time["sample_image"]
                    [json_time] = time["sample_json"]
                    [tensor_time] = time["sample_tensor"]
                    assert image_time == time_s
                    assert json_time == time_s
                    assert tensor_time == time_s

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
            _, data_times = dataset.get(time=time_s, duration=2)
            assert data_times["sample_image"] == sorted(data_times["sample_image"])

            # TODO
            numpy.testing.assert_equal(
                actual=list(dataset.items(time=0.)),
                desired=items,
            )

