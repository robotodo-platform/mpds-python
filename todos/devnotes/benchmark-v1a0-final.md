# v1a0 performance parity

Final verification for [#3](https://github.com/robotodo-platform/mpds-python/issues/3).

**Conclusion:** practical parity with published `mpds==0.3.1a1` for the tested CPU workloads, with the residual regressions below accepted for v1a0. Do not add Dataset read-ahead or additional execution infrastructure for this milestone.

## Setup

- Core: `705d777099de4a437c966e926e2b0e6842a538e2`; Python: `a3b8df1dc19fc5131b28e8404193a2dffd404f08` (before this report).
- Intel Core i5-12400F, 6 physical cores / 12 logical CPUs; CPython 3.11.2. Release builds; identical input files and requested codec settings within each comparison.
- Generated fixtures from the published v0 package using `todos/devbenchmarks/generate_parity_fixture.py`: 60 frames per camera, 320x180 RGB, 25 fps, JSON task description. The historical episode was unavailable; these are new controlled comparisons, not reproductions of the historical absolute timings. Historical golden comparisons also had a frame-count discrepancy.
- Decode: one codec thread; v1 H.264 `max-threads=1`; AV1 `n-threads=1`, `max-frame-delay=1`, grain enabled, deblock/cdef/restoration enabled. CPU encode: x264 medium, CRF 23, one thread, GOP 60, B=0 or B=3, matching generated input hashes.
- Five warmups per process, three alternating-order rounds of ten measured iterations per version and case. Reported values are pooled medians. Nonzero point reads use 20 iterations per coordinate/version, five warmups. Read timing includes open and selected operation but excludes close and post-timing checks; encode includes create, write and finalize. CPU time is process CPU time, not wall time.
- Read benchmarks distinguish NumPy-materialized results from wrapper-only results. All paired counts agree. Independent CPU encode decoding checks frame count and quality; Orin checks timeline, sensor values, image schema, CPU decode, seeks and ownership.

## Read results

Milliseconds (lower is better). Wall and CPU columns show v0 → v1; Δ is the relative change from v0.

| Three-camera workload | Wall | Wall Δ | CPU | CPU Δ |
| --- | ---: | ---: | ---: | ---: |
| H.264 point, wrappers | 7.890 → 3.573 | -54.7% | 16.540 → 8.003 | -51.6% |
| H.264 point, arrays | 9.259 → 3.482 | -62.4% | 18.844 → 7.954 | -57.8% |
| H.264 to_dict, wrappers | 45.881 → 47.346 | +3.2% | 127.391 → 137.194 | +7.7% |
| H.264 to_dict, arrays | 93.124 → 48.262 | -48.2% | 174.035 → 139.368 | -19.9% |
| H.264 ordered scan, wrappers | 48.829 → 48.280 | -1.1% | 133.398 → 139.835 | +4.8% |
| AV1 point, wrappers | 7.226 → 3.449 | -52.3% | 19.643 → 7.458 | -62.0% |
| AV1 point, arrays | 7.588 → 3.256 | -57.1% | 20.179 → 6.949 | -65.6% |
| AV1 to_dict, wrappers | 44.170 → 49.868 | +12.9% | 130.158 → 145.465 | +11.8% |
| AV1 to_dict, arrays | 55.266 → 49.087 | -11.2% | 141.372 → 143.576 | +1.6% |
| AV1 ordered scan, wrappers | 46.066 → 50.159 | +8.9% | 133.252 → 146.514 | +10.0% |

### Nonzero point reads

Three cameras, fully materialized, same fresh-open semantics for both versions.

| Codec | Coordinate | Wall v0 → v1 | CPU v0 → v1 |
| --- | --- | ---: | ---: |
| H.264 | 12/25 | 15.657 → 11.250 | 38.513 → 30.004 |
| H.264 | 37/25 | 28.536 → 26.038 | 42.452 → 36.449 |
| H.264 | 59/25 | 23.375 → 19.864 | 54.720 → 48.377 |
| AV1 | 12/25 | 14.120 → 13.527 | 39.882 → 37.477 |
| AV1 | 37/25 | 31.074 → 30.736 | 90.251 → 89.796 |
| AV1 | 59/25 | 42.793 → 43.812 | 124.617 → 127.989 |

### Multicolumn scaling

Full materialization, 60 frames per camera.

| Codec | Cameras | Wall v0 → v1 | Wall Δ | CPU v0 → v1 | CPU Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| H.264 | 1 | 48.811 → 44.221 | -9.4% | 51.109 → 44.730 | -12.5% |
| H.264 | 2 | 71.456 → 46.121 | -35.5% | 110.340 → 91.251 | -17.3% |
| H.264 | 4 | 110.056 → 49.740 | -54.8% | 239.007 → 185.720 | -22.3% |
| H.264 | 8 | 198.785 → 67.850 | -65.9% | 614.563 → 467.140 | -24.0% |
| AV1 | 1 | 42.213 → 46.724 | +10.7% | 43.653 → 47.953 | +9.9% |
| AV1 | 2 | 49.126 → 47.998 | -2.3% | 90.393 → 95.694 | +5.9% |
| AV1 | 4 | 59.838 → 51.954 | -13.2% | 191.603 → 196.354 | +2.5% |
| AV1 | 8 | 101.043 → 73.616 | -27.1% | 514.682 → 502.750 | -2.3% |

Eight-camera ordered scans: H.264 wall 84.253 → 68.279 ms (-19.0%), CPU 502.957 → 470.749 ms (-6.4%); AV1 wall 75.947 → 76.380 ms (+0.6%), CPU 477.782 → 521.080 ms (+9.1%).

The final implementation uses codec-owned GStreamer streaming tasks and concurrent indexed column reads, with one outstanding read per column. Ordered scans use the same execution path with coordinate-ordered completion delivery. No per-read threads or separate Dataset executor. Prior affinity/hardware-counter investigation found that the eight-camera CPU overhead was predominantly associated with SMT contention: AV1 synchronous and asynchronous candidates executed approximately the same number of instructions, with cycles increasing on all 12 logical CPUs and largely converging when restricted to six physical cores. Affinity is diagnostic only; the final results use normal scheduling. Counters included startup, warmup and teardown; they are not an isolated decoder profile.

## CPU encoding

| Workload | Wall v0 → v1 | Wall Δ | CPU v0 → v1 | CPU Δ |
| --- | ---: | ---: | ---: | ---: |
| 1 RGB frame, B=0 | 3.067 → 4.129 | +34.6% | 2.997 → 3.901 | +30.2% |
| 60 RGB frames, B=0 | 304.253 → 303.225 | -0.3% | 304.094 → 305.407 | +0.4% |
| 60 RGB frames, B=3 | 273.399 → 275.401 | +0.7% | 273.231 → 277.693 | +1.6% |
| 60 gray frames, B=0 | 45.369 → 44.561 | -1.8% | 45.253 → 46.777 | +3.4% |

## Jetson Orin

Same B=0 NVENC H.264 workload as the historical v1 benchmark: three 800x600 cameras, 60 frames each, 200 samples per sensor column, five warmups and seven measured runs. CPython 3.10, NumPy 1.26.1. Input SHA-256: `31d7f386caf365a27a03855735b52e053ee9cb3b001471aa1eb5256e53c4db3f`.

| Build | Total latency (ms) | CPU (ms) | Aggregate fps | Row write p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Historical v1 | 151.706 | 563.711 | 1186.508 | 0.351 / 1.148 |
| Async decoder v1 (dc11faf) | 163.508 | 627.742 | 1100.861 | 0.301 / 2.108 |
| Final v1 | 166.022 | 632.139 | 1084.196 | 0.293 / 2.672 |

Final workload correctness passed. No comparable published-v0 hardware baseline exists: these are v1 historical comparisons, not a hardware parity claim. Final total latency is 9.4% higher than the historical v1 run; CPU is 12.1% higher. Tail write latency also increased. B-frame NVIDIA roundtrip and RTX/full CUDA performance are outside this performance-parity closure.

## Accepted regressions

- Single-frame encoding: +1.062 ms (+34.6%) wall, +0.904 ms CPU. Sustained encode is at practical parity.
- Single-camera AV1 materialization: +4.511 ms (+10.7%) wall, +9.9% CPU. Multicamera materialization is faster than v0, with small CPU increases for two/four cameras.
- Wrapper-only reads: H.264 three-camera to_dict +3.2% wall; AV1 three-camera to_dict +12.9% wall, ordered scan +8.9% wall and +10.0% CPU. Eight-camera AV1 ordered scan +0.6% wall and +9.1% CPU.
- AV1 last-frame fresh point +2.4% wall; sustained encoding CPU deltas up to +3.4%. These measured gaps are accepted, not claimed eliminated.
- Orin historical-v1 differences above are recorded, not interpreted as v0 regressions.

Bounded queue read-ahead and further GStreamer wakeup optimization are deferred until representative profiling establishes a need.

## Validation and provenance

- Native Release: 24/24 tests passed; 60/60 repeated concurrency, x264 timing and golden tests.
- Python dataset, codec adapter and generic dataset tests: 121 passed, 2 skipped (optional pandas/rich unavailable).
- Final x86-64 benchmark wheel `0.3.1a1.dev46`: SHA-256 `231e261d1db25ed507d4e47c124e18368561caa598a206ac98267ed08142416a`. Core: `68f026b11d9e26a7d867e78dd871f66a281d7f84f71b9ed237de01f99f2be868`. Loaded core hashes verified against the installed Release core.
- Final ARM64 benchmark wheel `0.3.1a1.dev45` (version supplied for archived source build): SHA-256 `5015fc39fe5c9d35cd3977c52b2bbe751a8cc35cd8a1719713660c1408560e10`. Core: `d4e9dbfee19cc8fd1e34405c82f3ff3ab68ab0ba2daf632fd29c7bb5df106be7`.
- Both benchmark wheels contain newly built core and bindings; the unchanged GStreamer runtime files were supplied from the previous candidate installation. This validates the tested execution paths, not independently distributable wheel packaging.
- Raw results (local, ignored build artifacts): `build/v1a0-perf/closure-{read,scaling,scan8,encode}.jsonl`, `closure-points/`, `closure-orin.json`, `final-pytest.log`; native logs `build/cross-column-tests/final-{test,repeat}.log` in mpds-core.
- Harnesses: `todos/devbenchmarks/benchmark_pypi.py`, `benchmark_pypi_matrix.py`, `benchmark_cpu_encode.py`, `benchmark_cpu_encode_matrix.py`, `benchmark_orin_nvenc.py`. Older profile and comparison artifacts remain under `build/v1a0-perf/profile-gst/`.
