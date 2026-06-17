# SPDX-License-Identifier: Apache-2.0

import io
import fractions
from typing import IO

import numpy
from mpds.dataset import MPDataset, MPTimeLike


def create_simple_dataset(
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
        metadata={
            "features": {
                "sample_image": {
                    "type": feature_types.get("video/*", "video/*"),
                    "time_base": str(time_base),
                },
                "sample_json": {
                    "type": feature_types.get("application/json", "application/json"),
                    "time_base": str(time_base),
                },
                "sample_tensor": {
                    "type": feature_types.get("application/x-npy", "application/x-npy"),
                    "time_base": str(time_base),
                },
            }
        },
    ) as dataset:
        for i in range(int(duration / time_base)):
            dataset.add(
                time=i * time_base,
                data={
                    "sample_image": numpy.zeros((240, 424, 3), dtype=numpy.uint8),
                    "sample_json": {"somekey": i},
                    "sample_tensor": numpy.empty((1,)),
                },
            )
    return resource


def create_simple_vfr_dataset(
    resource: str | IO | None = None,
):
    if resource is None:
        resource = io.BytesIO()
    
    with MPDataset.create(
        resource,
        metadata={
            "features": {
                "sample_image": {
                    "type": "video/h265",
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
        # TODO customizable
        rng = numpy.random.default_rng(seed=42)
        num_frames = 1_000
        # TODO paramize time base
        frame_times = numpy.sort(
            numpy.unique(
                rng.uniform(low=0, high=num_frames, size=num_frames).astype(int)
            )
        )
        for frame_time in frame_times:
            frame_data = {
                "sample_image": rng.integers(0, 255, size=(16, 16, 3), dtype=numpy.uint8),
                "sample_json": {"count": int(frame_time)},
                "sample_tensor": numpy.asarray(int(frame_time)),
            }
            # frame_data.pop(
            #     rng.choice(list(frame_data.keys()), replace=False)
            # )
            dataset.add(
                time=frame_time,
                data=frame_data,
            )

    return resource