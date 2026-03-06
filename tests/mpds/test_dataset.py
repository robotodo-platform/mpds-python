

import io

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
            for time_s in range(10):
                dataset.add(
                    time=time_s,
                    data={
                        "sample_image": numpy.full((2, 2, 3), time_s % 255, dtype=numpy.uint8),
                        "sample_json": {"count": time_s},
                        "sample_tensor": time_s,
                    }, 
                )

        with MPDataset.open(buffer) as dataset:
            for time_s in range(10):
                data, time = dataset.get(time=time_s, duration=1)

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

