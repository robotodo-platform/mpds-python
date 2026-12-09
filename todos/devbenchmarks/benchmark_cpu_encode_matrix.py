# SPDX-License-Identifier: Apache-2.0
"""Serial CPU encoder comparison with warmups and alternating package order."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline', default='build/pypi-benchmark/baseline')
p.add_argument('--candidate', default='build/pypi-benchmark/p0-final')
p.add_argument('--runtime-root', default='build/perf-fix/runtime-p0')
p.add_argument('--output', default='build/perf-fix/cpu-encode-p0-final.jsonl')
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--iterations', type=int, help='Override iterations per case')
a = p.parse_args()
if min(a.warmup, a.rounds) < 1:
    p.error('warmups and rounds must be positive')
r = Path(__file__).resolve().parents[2]
env = dict(os.environ, PYTHONPATH=str((r / a.runtime_root).resolve()))
output = r / a.output
output.parent.mkdir(parents=True, exist_ok=True)
with output.open('w') as f:
    for repeat in range(a.rounds):
        for frames, gray, bframes in [(1, False, 0), (60, False, 0), (60, False, 3), (60, True, 0)]:
            versions = [('baseline', a.baseline), ('candidate', a.candidate)]
            if repeat % 2:
                versions.reverse()
            for version, package in versions:
                cmd = [sys.executable, str(Path(__file__).with_name('benchmark_cpu_encode.py')),
                       '--package-root', str((r / package).resolve()),
                       '--output', str(output.parent / f'encode/{version}-{frames}-{gray}-{bframes}.mp4'),
                       '--frames', str(frames), '--bframes', str(bframes),
                       '--warmup', str(a.warmup), '--iterations', str(a.iterations or (20 if frames > 1 else 40))]
                if gray:
                    cmd.append('--gray')
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
                if proc.returncode:
                    raise RuntimeError(f'{cmd}\n{proc.stderr}')
                d = json.loads(proc.stdout)
                if not Path(d['package']).is_relative_to((r / package).resolve()):
                    raise RuntimeError(f'Unexpected package: {d["package"]}')
                d.update(version=version, repeat=repeat, input_frames=frames)
                f.write(json.dumps(d) + '\n')
                f.flush()
                print(repeat, frames, 'gray' if gray else 'rgb', bframes, version,
                      round(statistics.median(v['combined_ms'] for v in d['rows']), 3), flush=True)
