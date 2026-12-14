# SPDX-License-Identifier: Apache-2.0
"""Generate a deterministic v0 fixture for cross-version Dataset benchmarks."""
import argparse
from fractions import Fraction
from pathlib import Path

import mpds
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--codec', choices=['h264', 'av1'], default='h264')
    p.add_argument('--columns', type=int, default=3)
    p.add_argument('--frames', type=int, default=60)
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--height', type=int, default=180)
    a = p.parse_args()
    if not hasattr(mpds, 'MPDataset'):
        p.error('run with the published v0 package')
    if min(a.frames, a.width, a.height) < 1 or a.columns < 0:
        p.error('invalid fixture dimensions')
    options = {'threads': '1', 'g': '60'}
    options.update({'preset': 'medium', 'crf': '23', 'bf': '0'} if a.codec == 'h264'
                   else {'crf': '30', 'cpu-used': '6'})
    features = {f'camera_{i}': {'type': f'video/{a.codec}', 'time_base': '1/25',
                              'image.mode': 'RGB', 'ffmpeg.encoder_options': options}
                for i in range(a.columns)}
    features['task_description'] = {'type': 'application/json', 'time_base': '1/25'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((a.height, a.width), dtype=np.uint16)
    with mpds.mp_use_device(None, num_threads=1):
        writer = mpds.MPDataset.create(str(a.output), metadata={'features': features})
        try:
            for i in range(a.frames):
                data = {'task_description': {'frame': i}}
                for j in range(a.columns):
                    plane = ((x * 3 + y * 5 + i * 7 + j * 19) % 256).astype(np.uint8)
                    data[f'camera_{j}'] = np.stack([plane, np.roll(plane, i % 11, 1),
                                                   np.roll(plane, j + 1, 0)], axis=-1)
                writer.append(time=Fraction(i, 25), data=data)
        finally:
            writer.close()


if __name__ == '__main__':
    main()
