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
a = p.parse_args()
if a.warmup < 1 or a.rounds < 1:
    p.error("warmup and rounds must be positive")
root = Path(__file__).resolve().parents[2]
output = root / a.output
output.parent.mkdir(parents=True, exist_ok=True)
fixtures = {
    "golden": root.parent / "mpds-core/tests/test_dataset/fixtures/dataset_v1.mpds.mp4",
    "episode": root / "workspaces/sample/episode_1.mpds.mp4",
}
cases = [("point", False), ("point", True), ("json", False), ("oneshot", False),
         ("oneshot", True), ("scan", False)]
with output.open("w") as f:
    for repeat in range(a.rounds):
        for label, fixture in fixtures.items():
            for case, materialize in cases:
                versions = [("baseline", a.baseline), ("fixed", a.candidate)]
                if repeat % 2:
                    versions.reverse()
                for version, package in versions:
                    iterations = 20 if label == "episode" and case in ("oneshot", "scan") else 40
                    cmd = [sys.executable, str(Path(__file__).with_name("benchmark_pypi.py")),
                           "--package-root", str(root / package), "--fixture", str(fixture),
                           "--cpu", "--threads", "1", "--case", case, "--coord", "0" if label == "episode" else "3/100",
                           "--warmup", str(a.warmup), "--iterations", str(iterations)]
                    if version == "fixed":
                        if label == "episode":
                            cmd += (["--decoder", "gstreamer:dav1ddec"] if a.explicit_decoder else [])
                            cmd += ["--decoder-option", "n-threads=1",
                                    "--decoder-option", "max-frame-delay=1",
                                    "--decoder-option", "apply-grain=true",
                                    "--decoder-option", "inloop-filters=deblock+cdef+restoration"]
                        else:
                            cmd += (["--decoder", "gstreamer:avdec_h264"] if a.explicit_decoder else [])
                            cmd += ["--decoder-option", "max-threads=1"]
                    if case == "json" and label == "episode":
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
