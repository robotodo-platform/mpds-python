# SPDX-License-Identifier: Apache-2.0

import io
import fractions

import PIL.Image
import numpy
from mpds.dataset import MPDataset


def create_dataset(duration: ... = 100):
    buffer = io.BytesIO()
    with MPDataset.create(
        buffer,
        time_base=fractions.Fraction(1, 1),
        metadata={
            "features": {
                "sample_image": {
                    "type": "video/*",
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
                time=i,
                data={
                    "sample_image": PIL.Image.new("RGB", (10, 10)),
                    "sample_json": {"somekey": 10},
                    "sample_tensor": numpy.empty((1,)),
                },
            )

    return buffer
