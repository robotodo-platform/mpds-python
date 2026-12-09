# SPDX-License-Identifier: Apache-2.0
"""Warmed CPU-only encode benchmark with independent file validation."""
import argparse
import ctypes
from fractions import Fraction
import gc
import hashlib
import json
import os
import resource
import subprocess
from pathlib import Path
import runpy
import sys
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--package-root', required=True)
p.add_argument('--output', required=True, help='Scratch MP4 overwritten per iteration')
p.add_argument('--native-library')
p.add_argument('--runtime-root')
p.add_argument('--callgrind', action='store_true', help='Enable Callgrind only after warmups')
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--iterations', type=int, default=20)
p.add_argument('--frames', type=int, default=60)
p.add_argument('--width', type=int, default=320)
p.add_argument('--height', type=int, default=180)
p.add_argument('--gray', action='store_true')
p.add_argument('--preset', default='medium')
p.add_argument('--crf', type=int, default=23)
p.add_argument('--bframes', type=int, default=0)
a = p.parse_args()
if min(a.warmup, a.iterations, a.frames, a.width, a.height) < 1:
    p.error('warmups, iterations, frames and dimensions must be positive')
sys.path.insert(0, str(Path(a.package_root).resolve()))
if a.native_library:
    if not a.runtime_root:
        p.error('--native-library requires --runtime-root')
    loader = runpy.run_path(str(Path(a.package_root) / 'mpds/_gst.py'))
    loader['_load_runtime']([str(Path(a.runtime_root) / 'mpds')])
    selected_core = ctypes.CDLL(str(Path(a.native_library).resolve()), mode=ctypes.RTLD_GLOBAL)
import mpds
import numpy as np
legacy = hasattr(mpds, 'MPDataset')
if legacy and a.native_library:
    p.error('explicit native library is only valid for the candidate')
if legacy:
    device_scope = mpds.mp_use_device(None, num_threads=1)
    device_scope.__enter__()
    options = {'features': {'camera': {
        'type': 'video/h264', 'time_base': '1/25', 'image.mode': 'L' if a.gray else 'RGB',
        'ffmpeg.encoder_options': {'preset': a.preset, 'crf': str(a.crf),
                                   'bf': str(a.bframes), 'g': '60', 'threads': '1',
                                   **({'color_range': 'pc'} if a.gray else {})},
    }}}
else:
    from mpds import CreateOptions, ColumnCreateOptions
    from mpds.device import DeviceSpec, DeviceType
    options = CreateOptions({
        'index': {'type': 'fraction'}, 'columns': {'camera': {
            'type': 'image', 'shape': [a.height, a.width] if a.gray else [a.height, a.width, 3],
            'format': 'gray' if a.gray else 'rgb24',
        }},
    }, column_options={'camera': ColumnCreateOptions(
        encoder='gstreamer:x264enc', device=DeviceSpec(DeviceType.CPU), time_base=Fraction(1, 25),
        encoder_options={'speed-preset': a.preset, 'pass': 'qual', 'quantizer': str(a.crf),
                         'threads': '1', 'bframes': str(a.bframes), 'key-int-max': '60'},
    )})
# Deterministic moving texture; all input construction is outside the timer.
y, x = np.indices((a.height, a.width), dtype=np.uint16)
frames = []
for i in range(a.frames):
    plane = ((x * 3 + y * 5 + i * 7) % 256).astype(np.uint8)
    image = plane if a.gray else np.stack([plane, np.roll(plane, i % 11, 1),
                                          np.roll(plane, i % 7, 0)], axis=-1)
    frames.append((Fraction(i, 25), image))
if legacy and a.gray:
    from mpds.data.image import Image, ImageMode
    payloads = [(t, Image(v, mode=ImageMode.L)) for t, v in frames]
else:
    payloads = frames
output = Path(a.output).resolve()
output.parent.mkdir(parents=True, exist_ok=True)

def run():
    cpu0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    if legacy:
        writer = mpds.MPDataset.create(str(output), metadata=options)
    else:
        writer = mpds.Dataset.create(str(output), options)
    t1 = time.perf_counter_ns()
    try:
        for timestamp, frame in payloads:
            if legacy:
                writer.append(time=timestamp, data={'camera': frame})
            else:
                writer.append({'camera': frame}, time=timestamp)
        t2 = time.perf_counter_ns()
    finally:
        writer.close()
    t3 = time.perf_counter_ns()
    return {'create_ms': (t1-t0)/1e6, 'write_ms': (t2-t1)/1e6,
            'finalize_ms': (t3-t2)/1e6, 'combined_ms': (t3-t0)/1e6,
            'cpu_ms': (time.process_time_ns()-cpu0)/1e6}

for _ in range(a.warmup):
    run()
gc.collect()
if a.callgrind:
    subprocess.run(['callgrind_control', '-i', 'on', str(os.getpid())], check=True, stdout=sys.stderr)
rows = [run() for _ in range(a.iterations)]
if a.callgrind:
    subprocess.run(['callgrind_control', '-i', 'off', str(os.getpid())], check=True, stdout=sys.stderr)
# Independent validation uses the same PyAV decoder for each produced file.
# Decoder work is outside the encoding benchmark, including finalization.
sys.path.append(str(Path(__file__).resolve().parents[2] / 'build/pypi-benchmark/baseline'))
import av
with av.open(str(output)) as container:
    stream = container.streams.video[0]
    info = {'codec': stream.codec_context.name, 'format': stream.codec_context.format.name,
            'profile': stream.codec_context.profile, 'time_base': str(stream.time_base),
            'average_rate': str(stream.average_rate),
            'color_range': int(stream.codec_context.color_range)}
    stream.codec_context.thread_count = 1
    decoded = list(container.decode(stream))
    timestamps = [Fraction(f.pts) * f.time_base for f in decoded]
    if timestamps != [t for t, _ in frames]:
        raise AssertionError(f'Unexpected decoded timestamps: {timestamps}')
    errors = []
    for frame, (_, original) in zip(decoded, frames):
        array = frame.to_ndarray(format='gray' if a.gray else 'rgb24')
        assert array.shape == original.shape
        errors.append(float(np.abs(array.astype(np.int16) - original.astype(np.int16)).mean()))
    info.update(frames=len(decoded), mean_absolute_error=float(np.mean(errors)),
                output_bytes=output.stat().st_size)
maps = Path('/proc/self/maps').read_text().splitlines()
library_paths = {component: sorted({line.split()[-1] for line in maps if component in line})
                 for component in ['libx264', 'libgstvideo', 'liborc-0.4']}
cores = sorted({line.split()[-1] for line in maps
                if 'libmpds_core.so' in line})
if a.native_library and cores != [str(Path(a.native_library).resolve())]:
    raise RuntimeError(f'Unexpected core loaded: {cores}')
print(json.dumps({'package': mpds.__file__, 'legacy': legacy, 'device': 'cpu',
                  'threads': 1, 'warmup': a.warmup, 'preset': a.preset, 'crf': a.crf,
                  'bframes': a.bframes, 'gray': a.gray, 'width': a.width, 'height': a.height,
                  'input_sha256': hashlib.sha256(b''.join(v.tobytes() for _, v in frames)).hexdigest(),
                  'native_libraries': cores, 'library_paths': library_paths,
                  'native_hashes': {v: hashlib.sha256(Path(v).read_bytes()).hexdigest() for v in cores},
                  'validation': info, 'rows': rows,
                  'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
if legacy:
    device_scope.__exit__(None, None, None)
