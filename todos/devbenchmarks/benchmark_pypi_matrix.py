# SPDX-License-Identifier: Apache-2.0
"""Run warmed, alternating PyPI/candidate benchmarks serially."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", default="build/pypi-benchmark/baseline")
p.add_argument("--candidate", default="build/pypi-benchmark/p0-final")
p.add_argument("--output", default="build/perf-fix/cpu-p0-final.jsonl")
p.add_argument("--runtime-root", default="build/perf-fix/runtime-p0")
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--explicit-decoder", action="store_true")
p.add_argument("--fixture", nargs=3, action="append", metavar=("LABEL", "PATH", "CODEC"),
               help="Use a specified fixture (h264 or av1); repeat for more fixtures")
p.add_argument("--iterations", type=int, help="Override iterations per case")
p.add_argument("--case", action="append", choices=["open", "index", "point", "json", "oneshot", "scan"],
               help="Run only selected read cases; repeat as needed")
p.add_argument("--materialized-only", action="store_true", help="Run only full NumPy materialization cases")
a = p.parse_args()
if a.warmup < 1 or a.rounds < 1:
    p.error("warmup and rounds must be positive")
root = Path(__file__).resolve().parents[2]
output = root / a.output
output.parent.mkdir(parents=True, exist_ok=True)
fixtures = ([(label, root / path, codec) for label, path, codec in a.fixture] if a.fixture else [
    ("golden", root.parent / "mpds-core/tests/test_dataset/fixtures/dataset_v1.mpds.mp4", "h264"),
    ("episode", root / "workspaces/sample/episode_1.mpds.mp4", "av1"),
])
if any(codec not in ('h264', 'av1') or not fixture.is_file() for _, fixture, codec in fixtures):
    p.error('fixtures must exist and use h264 or av1')
cases = [("point", False), ("point", True), ("json", False), ("oneshot", False),
         ("oneshot", True), ("scan", False)]
if a.case:
    cases += [(case, False) for case in ("open", "index") if case in a.case]
cases = [(case, mat) for case, mat in cases
         if (not a.case or case in a.case) and (not a.materialized_only or mat)]
if not cases:
    p.error('no benchmark cases selected')
with output.open("w") as f:
    for repeat in range(a.rounds):
        for label, fixture, codec in fixtures:
            for case, materialize in cases:
                versions = [("baseline", a.baseline), ("fixed", a.candidate)]
                if repeat % 2:
                    versions.reverse()
                for version, package in versions:
                    iterations = a.iterations or (20 if label != "golden" and case in ("oneshot", "scan") else 40)
                    cmd = [sys.executable, str(Path(__file__).with_name("benchmark_pypi.py")),
                           "--package-root", str(root / package), "--fixture", str(fixture),
                           "--cpu", "--threads", "1", "--case", case, "--coord", "3/100" if label == "golden" else "0",
                           "--warmup", str(a.warmup), "--iterations", str(iterations)]
                    if version == "fixed":
                        if codec == "av1":
                            cmd += (["--decoder", "gstreamer:dav1ddec"] if a.explicit_decoder else [])
                            cmd += ["--decoder-option", "n-threads=1",
                                    "--decoder-option", "max-frame-delay=1",
                                    "--decoder-option", "apply-grain=true",
                                    "--decoder-option", "inloop-filters=deblock+cdef+restoration"]
                        else:
                            cmd += (["--decoder", "gstreamer:avdec_h264"] if a.explicit_decoder else [])
                            cmd += ["--decoder-option", "max-threads=1"]
                    if case == "json" and label != "golden":
                        cmd += ["--keys", "task_description"]
                    if materialize:
                        cmd += ["--materialize"]
                    env = dict(os.environ)
                    env["PYTHONPATH"] = str((root / a.runtime_root).resolve())
                    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True,
                                          check=True, timeout=180)
                    d = json.loads(proc.stdout)
                    d.update(version=version, label=label, repeat=repeat)
                    if not Path(d["package"]).is_relative_to((root / package).resolve()):
                        raise RuntimeError(f"Unexpected package loaded: {d['package']}")
                    f.write(json.dumps(d) + "\n")
                    f.flush()
                    median = statistics.median(r["combined_ms"] for r in d["rows"])
                    print(repeat, label, case, "arrays" if materialize else "wrappers",
                          version, round(median, 3), flush=True)
