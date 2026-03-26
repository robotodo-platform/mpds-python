# SPDX-License-Identifier: Apache-2.0

import io
import fractions

import PIL.Image
import numpy
from mpds.dataset import MPDataset, MPTimeLike


def create_dataset(
    duration: MPTimeLike = 100,
    time_base: MPTimeLike = fractions.Fraction(1, 1),
):
    buffer = io.BytesIO()
    with MPDataset.create(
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
    ) as dataset:
        for i in range(duration):
            dataset.add(
                time=i * time_base,
                data={
                    "sample_image": PIL.Image.new("RGB", (20, 20)),
                    "sample_json": {"somekey": 10},
                    "sample_tensor": numpy.empty((1,)),
                },
            )

    return buffer
