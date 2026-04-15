# SPDX-License-Identifier: Apache-2.0

import io
import fractions
from typing import IO

import numpy
from mpds.dataset import MPDataset, MPTimeLike


def create_dataset(
    resource: str | IO | None = None,
    duration: MPTimeLike = 100,
    time_base: MPTimeLike = fractions.Fraction(1, 1),
    feature_types: dict[str, str] = {},
):
    feature_types = {
        "video/*": "video/*",
        "application/json": "application/json",
        "application/x-npy": "application/x-npy",
        **feature_types,
    }
    if resource is None:
        resource = io.BytesIO()
    with MPDataset.create(
        resource,
        time_base=time_base,
        metadata={
            "features": {
                "sample_image": {
                    "type": feature_types.get("video/*", "video/*"),
                },
                "sample_json": {
                    "type": feature_types.get("application/json", "application/json"),
                },
                "sample_tensor": {
                    "type": feature_types.get("application/x-npy", "application/x-npy"),
                },
            }
        },
    ) as dataset:
        # TODO
        for i in range(int(duration / time_base)):
            dataset.add(
                time=i * time_base,
                data={
                    "sample_image": numpy.zeros((20, 20, 3), dtype=numpy.uint8),
                    "sample_json": {"somekey": i},
                    "sample_tensor": numpy.empty((1,)),
                },
            )

    return resource
