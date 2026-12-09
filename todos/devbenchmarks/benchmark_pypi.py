# SPDX-License-Identifier: Apache-2.0
"""Worker for an isolated current/PyPI MPDS comparison (see benchmark report)."""
import argparse
import cProfile
import gc
import hashlib
import json
import os
import resource
import subprocess
from pathlib import Path
import sys
import time
from fractions import Fraction

p = argparse.ArgumentParser()
p.add_argument('--package-root', required=True)
p.add_argument('--native-library', help='Select an explicit candidate core build before importing extensions')
p.add_argument('--runtime-root', help='Runtime package root required with --native-library')
p.add_argument('--fixture', required=True)
p.add_argument('--case', choices=['open', 'index', 'point', 'json', 'oneshot', 'scan'], default='oneshot')
p.add_argument('--iterations', type=int, default=40)
p.add_argument('--callgrind', action='store_true', help='Enable Callgrind only after warmups')
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--profile')
p.add_argument('--coord', default='3/100')
p.add_argument('--keys', nargs='+')
p.add_argument('--cpu', action='store_true')
p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
p.add_argument('--materialize', action='store_true')
p.add_argument('--threads', type=int)
p.add_argument('--decoder')
p.add_argument('--decoder-option', action='append', default=[])
a = p.parse_args()
if a.warmup < 1:
    p.error("--warmup must be at least 1; initialization is excluded from benchmarks")
if a.threads is not None and a.threads < 1:
    p.error("--threads must be positive")
if a.iterations < 1:
    p.error("--iterations must be at least 1")
sys.path.insert(0, str(Path(a.package_root).resolve()))
t_import = time.perf_counter_ns()
if a.native_library:
    if not a.runtime_root:
        p.error('--native-library requires --runtime-root')
    import ctypes
    import runpy
    loader = runpy.run_path(str(Path(a.package_root) / 'mpds/_gst.py'))
    loader['_load_runtime']([str(Path(a.runtime_root) / 'mpds')])
    selected_core = ctypes.CDLL(str(Path(a.native_library).resolve()),
                               mode=ctypes.RTLD_GLOBAL)
import mpds
import numpy as np
import_ns = time.perf_counter_ns() - t_import
legacy = hasattr(mpds, 'MPDataset')
Dataset = mpds.MPDataset if legacy else mpds.Dataset
if legacy and a.native_library:
    p.error('--native-library is only supported for candidate core builds')
if legacy and a.device != 'cpu' and not a.cpu:
    p.error('Published v0 has no official CUDA/hwaccel support; benchmark it on CPU only')
kwargs = {}
if a.cpu:
    a.device = 'cpu'
a.cpu = a.device == 'cpu'
legacy_device = None
if legacy:
    legacy_device = mpds.mp_use_device(None, num_threads=a.threads)
    legacy_device.__enter__()
if not legacy:
    from mpds import OpenOptions, ColumnOpenOptions
    from mpds.device import DeviceSpec, DeviceType
    # Obtain keys outside the measured region.
    d = Dataset.open(a.fixture)
    keys = [k for k, v in d.spec['columns'].items() if v['type'] == 'image']
    d.close()
    decoder_options = dict(option.split('=', 1) for option in a.decoder_option)
    kwargs['options'] = OpenOptions(column_options={
        k: ColumnOpenOptions(device=DeviceSpec(DeviceType.CPU) if a.cpu else DeviceSpec(DeviceType.CUDA, 0),
                             decoder=a.decoder, decoder_options=decoder_options)
        for k in keys})

def materialize(value):
    if isinstance(value, dict):
        return {k: materialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [materialize(v) for v in value]
    if hasattr(value, '__array__'):
        return np.asarray(value)
    return value


def run():
    cpu0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    d = Dataset.open(a.fixture, **kwargs)
    t1 = time.perf_counter_ns()
    try:
        if a.case == 'open':
            value = None
        elif a.case == 'index':
            value = list(d.timeline if legacy else d.index)
        elif a.case == 'point':
            value = d[Fraction(a.coord)]
        elif a.case == 'json':
            value = d[:, a.keys or ['sample_data']].to_dict()
        elif a.case == 'oneshot':
            value = d.to_dict()
        else:
            value = list(d.enumerate())
        if a.materialize:
            value = materialize(value)
        t2 = time.perf_counter_ns()
        cpu2 = time.process_time_ns()
        # Force image/tensor access after timing to verify lazy wrappers have data.
        if isinstance(value, dict):
            counts = {k: len(v) if isinstance(v, list) else 1 for k, v in value.items()}
            for v in value.values():
                first = v[0] if isinstance(v, list) and v else v
                if not isinstance(first, (dict, str, int, float, type(None))):
                    assert np.asarray(first).size > 0
        else:
            counts = len(value) if value is not None else None
    finally:
        d.close()
    t3 = time.perf_counter_ns()
    return {'open_ms': (t1-t0)/1e6, 'read_ms': (t2-t1)/1e6,
            'combined_ms': (t2-t0)/1e6, 'cpu_ms': (cpu2-cpu0)/1e6,
            'close_and_check_ms': (t3-t2)/1e6}, counts

for _ in range(a.warmup):
    run()
gc.collect()
if a.callgrind:
    subprocess.run(['callgrind_control', '-i', 'on', str(os.getpid())], check=True, stdout=sys.stderr)
prof = cProfile.Profile() if a.profile else None
if prof:
    prof.enable()
rows = []
for _ in range(a.iterations):
    row, counts = run()
    rows.append(row)
if a.callgrind:
    subprocess.run(['callgrind_control', '-i', 'off', str(os.getpid())], check=True, stdout=sys.stderr)
if prof:
    prof.disable()
    prof.dump_stats(a.profile)
native_libraries = []
library_paths = {}
if sys.platform.startswith("linux"):
    native_libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                               if "libmpds_core.so" in line})
    maps = Path("/proc/self/maps").read_text().splitlines()
    for component in ["libgstreamer", "libgstvideo", "libgstcodecparsers", "libgstpbutils", "libgstapp", "liborc-0.4", "libdav1d"]:
        library_paths[component] = sorted({line.split()[-1] for line in maps if component in line})
if a.native_library and native_libraries != [str(Path(a.native_library).resolve())]:
    raise RuntimeError(f'Unexpected core library loaded: {native_libraries}')
native_hashes = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                 for path in native_libraries}
print(json.dumps({'native_libraries': native_libraries, 'native_hashes': native_hashes, 'library_paths': library_paths, 'warmup': a.warmup,
                  'package': mpds.__file__, 'legacy': legacy, 'import_ms': import_ns/1e6,
                  'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'case': a.case, 'fixture': a.fixture, 'cpu': a.cpu, 'device': a.device, 'threads': a.threads, 'decoder': a.decoder, 'decoder_options': a.decoder_option, 'materialize': a.materialize, 'counts': counts, 'rows': rows}))

if legacy_device is not None:
    legacy_device.__exit__(None, None, None)
