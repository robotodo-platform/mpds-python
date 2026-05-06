# SPDX-License-Identifier: Apache-2.0

import io
from typing import IO

import numpy
from mpds.dataset import MPDataset


def create_simple_vfr_dataset(
    resource: str | IO | None = None,
):
    if resource is None:
        resource = io.BytesIO()
    
    with MPDataset.create(
        resource,
        time_base=1,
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