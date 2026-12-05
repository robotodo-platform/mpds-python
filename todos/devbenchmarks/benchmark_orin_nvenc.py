# SPDX-License-Identifier: Apache-2.0
"""Warmed Orin NVENC dataset benchmark; no published-v0 hardware comparison."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from mpds import Dataset, CreateOptions, ColumnCreateOptions, OpenOptions, ColumnOpenOptions
from mpds.device import DeviceSpec, DeviceType
from mpds.datatypes.image import ImageFormat

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', required=True)
p.add_argument('--results', help='Write structured results separately from native plugin output')
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--iterations', type=int, default=7)
p.add_argument('--seconds', type=int, default=2)
p.add_argument('--width', type=int, default=800)
p.add_argument('--height', type=int, default=600)
p.add_argument('--cameras', type=int, default=3)
a = p.parse_args()
if min(a.warmup, a.iterations, a.seconds, a.width, a.height, a.cameras) < 1:
    p.error('warmups, iterations, duration, dimensions and cameras must be positive')
output = Path(a.output).resolve()
output.parent.mkdir(parents=True, exist_ok=True)
cameras = [f'camera_{i}' for i in range(a.cameras)]
columns = {k: {'type': 'image', 'shape': [a.height, a.width, 3], 'format': 'rgb24'} for k in cameras}
columns.update({'imu': {'type': 'tensor', 'shape': [6], 'dtype': 'float32'},
                'joints': {'type': 'tensor', 'shape': [12], 'dtype': 'float32'},
                'status': {'type': 'object'}})
settings = {'framerate': '30/1', 'num-B-Frames': '0', 'iframeinterval': '30', 'idrinterval': '30', 'bitrate': '4000000'}
create_options = CreateOptions({'index': {'type': 'fraction'}, 'columns': columns},
    column_options={
        **{k: ColumnCreateOptions(encoder='gstreamer:nvv4l2h264enc',
                                 device=DeviceSpec(DeviceType.CUDA, 0), timescale=30000,
                                 encoder_options=settings) for k in cameras},
        **{k: ColumnCreateOptions(timescale=30000) for k in ['imu', 'joints', 'status']},
    })
read_options = OpenOptions(column_options={
    k: ColumnOpenOptions(decoder='gstreamer:avdec_h264', device=DeviceSpec(DeviceType.CPU),
                         decoder_options={'max-threads': '1'}) for k in cameras})
# Capture/input generation is excluded; every measured iteration receives identical rows.
x = np.arange(a.width, dtype=np.uint16)[None, :]
y = np.arange(a.height, dtype=np.uint16)[:, None]
backgrounds = []
for i in range(a.cameras):
    base = np.empty((a.height, a.width, 3), np.uint8)
    base[:, :, 0] = (x + i * 32) % 256
    base[:, :, 1] = (y + i * 43) % 256
    base[:, :, 2] = (x // 2 + y // 2 + i * 35) % 256
    backgrounds.append(base)
rows = []
video_times, sensor_times = [], []
for tick in range(a.seconds * 300):
    row = {}
    if tick % 10 == 0:
        i = tick // 10
        video_times.append(Fraction(tick, 300))
        for c, key in enumerate(cameras):
            frame = np.roll(backgrounds[c], (i + c * 5) % 37, axis=1)
            h, w = min(90, a.height), min(100, a.width)
            px = (i * 7 + c * 130) % max(1, a.width - w + 1)
            py = (i * 3 + c * 107) % max(1, a.height - h + 1)
            frame[py:py+h, px:px+w] = (240, 60 + c * 25 % 160, 30 + c * 30 % 200)
            row[key] = frame
    if tick % 3 == 0:
        sensor_times.append(Fraction(tick, 300))
        row.update(imu=np.full(6, tick, np.float32), joints=np.arange(12, dtype=np.float32) + tick,
                   status={'seq': tick // 3, 'valid': True})
    if row:
        rows.append((Fraction(tick, 300), row))
digest = hashlib.sha256()
for timestamp, row in rows:
    digest.update(str(timestamp).encode())
    for key, value in row.items():
        digest.update(key.encode())
        digest.update(value.tobytes() if isinstance(value, np.ndarray) else json.dumps(value).encode())

def run():
    latencies = []
    cpu_start = time.process_time()
    t0 = time.perf_counter_ns()
    writer = Dataset.create(str(output), create_options)
    t1 = time.perf_counter_ns()
    try:
        for timestamp, row in rows:
            begin = time.perf_counter_ns()
            writer.__mpdataset_write__(timestamp, row)
            latencies.append((time.perf_counter_ns()-begin)/1e6)
        t2 = time.perf_counter_ns()
    finally:
        writer.close()
    t3 = time.perf_counter_ns()
    return {'create_ms': (t1-t0)/1e6, 'write_ms': (t2-t1)/1e6,
            'finalize_ms': (t3-t2)/1e6, 'combined_ms': (t3-t0)/1e6,
            'cpu_ms': (time.process_time()-cpu_start)*1000,
            'row_write_p50_ms': float(np.median(latencies)),
            'row_write_p95_ms': float(np.percentile(latencies, 95)),
            'aggregate_video_fps': len(video_times)*a.cameras/((t3-t0)/1e9)}

for _ in range(a.warmup):
    run()
measurements = [run() for _ in range(a.iterations)]
# Full validation is outside every encoding timer and uses independent CPU decoding.
reader = Dataset.open(str(output), read_options)
try:
    values = reader.to_dict()
    assert all(len(values[k]) == len(video_times) for k in cameras)
    assert all(len(values[k]) == len(sensor_times) for k in ['imu', 'joints', 'status'])
    timeline = list(reader.enumerate())
    assert [timestamp for timestamp, _ in timeline] == [timestamp for timestamp, _ in rows]
    for (timestamp, expected), (actual_time, actual) in zip(rows, timeline):
        assert timestamp == actual_time and actual.keys() == expected.keys()
        for key in ['imu', 'joints']:
            if key in expected:
                np.testing.assert_array_equal(np.asarray(actual[key]), expected[key])
        if 'status' in expected:
            assert actual['status'] == expected['status']
    for key in cameras:
        for frame in values[key]:
            assert frame.format == ImageFormat.RGB24
            array = np.asarray(frame)
            assert array.dtype == np.uint8 and array.shape == (a.height, a.width, 3)
    # Seek after traversing the full file, with retained results alive.
    for timestamp in [video_times[-1], video_times[0], video_times[len(video_times)//2]]:
        row = reader[timestamp]
        assert all(k in row for k in cameras)
finally:
    reader.close()
assert np.asarray(values[cameras[0]][0]).shape == (a.height, a.width, 3)
paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                if any(name in line for name in ['libmpds_core.so', 'libgstnvvideo4linux2.so', 'libgstnvvidconv.so', 'libgstreamer-1.0'])})
result = {'device': 'Jetson Orin NVENC 0', 'encoder': 'nvv4l2h264enc',
                  'encoder_options': settings, 'warmup': a.warmup, 'iterations': a.iterations,
                  'width': a.width, 'height': a.height, 'cameras': a.cameras,
                  'video_frames_per_camera': len(video_times), 'sensor_samples_per_column': len(sensor_times),
                  'input_sha256': digest.hexdigest(), 'native_libraries': paths,
                  'library_hashes': {v: hashlib.sha256(Path(v).read_bytes()).hexdigest() for v in paths},
                  'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'validation': 'complete counts/timeline/sensors/schema-format/CPU decode/seek/ownership',
                  'rows': measurements}
if a.results:
    Path(a.results).write_text(json.dumps(result) + '\n')
print(json.dumps(result))
