# PyPI CPU parity and Orin NVENC investigation — 2026-11-19

**P0 remains open:** avoidable costs have been removed, but fresh AV1 point reads and single-frame CPU encoding still regress. Fresh open + complete episode read with all RGB arrays takes **205.757 ms versus 208.869 ms** for published v0. Fresh materialized point reads take **5.558 versus 4.724 ms**. The validated Orin NVENC B=0 workload passes; optional B=2 loses a frame even in standalone GStreamer.

## CPU fresh open + read

Medians include fresh `.open()` plus the requested read. Ratio is candidate/PyPI; above 1 means slower. Candidate p95 is empirical nearest-rank. The same physical CPU is used throughout.

| Fixture / operation | PyPI median ms | Candidate median ms | Ratio | Candidate p95 ms |
| --- | ---: | ---: | ---: | ---: |
| golden / point wrappers | 2.945 | 1.758 | 0.597 | 2.194 |
| golden / point all arrays | 3.128 | 1.835 | 0.587 | 2.315 |
| golden / json | 1.013 | 0.256 | 0.253 | 0.370 |
| golden / oneshot wrappers | 10.061 | 9.972 | 0.991 | 10.701 |
| golden / oneshot all arrays | 11.661 | 9.945 | 0.853 | 10.388 |
| golden / scan wrappers | 10.267 | 9.912 | 0.965 | 10.338 |
| episode / point wrappers | 4.502 | 5.517 | 1.226 | 5.945 |
| episode / point all arrays | 4.724 | 5.558 | 1.176 | 6.213 |
| episode / json | 7.521 | 3.949 | 0.525 | 6.130 |
| episode / oneshot wrappers | 190.422 | 204.241 | 1.073 | 223.530 |
| episode / oneshot all arrays | 208.869 | 205.757 | 0.985 | 213.731 |
| episode / scan wrappers | 206.279 | 207.273 | 1.005 | 218.512 |

## CPU create + encode + finalize

| Input / B-frames | PyPI median ms | Candidate median ms | Ratio | Candidate p95 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 RGB / B=0 | 3.324 | 3.978 | 1.197 | 5.241 |
| 60 RGB / B=0 | 321.333 | 322.747 | 1.004 | 331.044 |
| 60 RGB / B=3 | 294.832 | 290.739 | 0.986 | 302.044 |
| 60 gray / B=0 | 46.871 | 45.709 | 0.975 | 48.774 |

## Controls

Baseline is the unmodified current [PyPI `mpds==0.3.1a1`](https://pypi.org/project/mpds/), verified on 2026-11-19, including prereleases. The distribution is named `mpds`; the repository is mpds-python. Every v0 comparison uses CPU. The workers reject v0 CUDA measurements.

CPU runs use the same Intel i5-12400F, CPython 3.14.10 and NumPy 2.5.4. Each batch performs **five complete warmups**, followed by 40 measured iterations (20 for full episode reads and multi-frame encodes). Three serial rounds alternate version order. No builds or profilers run alongside accepted measurements. Governor is `powersave`; frequency and affinity are not pinned. These are observed distributions, not statistically established equivalence margins.

Decoder selection is automatic within the requested CPU device. Each stream uses one decoder thread. AV1 candidate options are `n-threads=1`, `max-frame-delay=1`, `apply-grain=true`, `inloop-filters=deblock+cdef+restoration`; H.264 uses `max-threads=1`. These controls prevent a false speedup from the dav1d plugin's different defaults. Production plugin defaults remain unchanged; default-quality parity is **not established** by these controlled results.

PyPI uses PyAV 18.0.0/dav1d 1.5.3; candidate uses GStreamer 1.28.9/gst-plugin-dav1d 0.15.4/dav1d 1.5.4. Encoder libraries also differ: PyAV x264 ABI 165, GStreamer x264 ABI 164. Both encode controls use medium preset, CRF 23, one thread, matching B-frame/GOP settings and full-range gray. This is public API parity testing on the same device, not a comparison of identical codec-library binaries.

Read timers start immediately before fresh `.open()` and stop after the read and optional recursive NumPy materialization. Import, options construction, validation, close and destruction are excluded. Encoding timers include fresh create, all writes and finalization; v0 defers substantial work until close. Input generation and independent PyAV output validation are outside encoding timers. Profiler measurements never enter acceptance timing tables.

## Interpretation

The baseline returns lazy image wrappers; the candidate eagerly produces the schema format. **All-arrays** rows include RGB materialization for both. Wrapper rows remain relevant public API latency and their regressions must not be hidden. Point reads use exact coordinates 0 for episode and 3/100 for golden. Full reads use `.to_dict()`; scans retain `list(enumerate())`; JSON selects only the data column.

Episode counts match: 102/103/101 camera frames, 467 values for each of six data columns, 476 scan rows. Golden has a correctness difference: v0 returns 23 video frames/30 rows, candidate 24/31; both return 11 JSON values. Golden full-read timings therefore cover different output counts. CPU encoding validates 1 or 60 frames at 320×180/25 fps, timestamps, B-frame decoding, RGB/gray pixels and encoded metadata. Passing these cases does not establish every v0 codec/API contract.

## Profile findings and fixes

**19 November native decoder follow-up (Release, after the initial
table):** The native `Dataset::read_impl()` now starts independent
selected video tracks concurrently; the GStreamer converter-input
preroll probe was restored after being inadvertently removed in
`8b24efa`. A native Debug build passed 22/23 CPU tests; the one
native-image encoder-duration failure also reproduces with the
pre-change native library. Python source behavior tests passed
135/135 with their dependencies available. Across two three-camera
episode fixtures, 72 decoded RGB images were byte-identical before
and after the optimization, including backward seeks.

| CPU decode, three cameras | v0 | Candidate before | Candidate after |
| --- | ---: | ---: | ---: |
| AV1 fresh materialized point | 4.54 ms | 5.33 ms | **2.62 ms** |
| H.264 fresh materialized point | 10.81 ms | 5.28 ms | **2.60 ms** |
| AV1 full materialized episode | 204.6 ms | 202.9 ms | **193.2 ms** |
| H.264 full materialized episode | 265.2 ms | 209.2 ms | **207.4 ms** |

The H.264 fixture was transcoded from the AV1 episode with the same
timestamps, camera dimensions and sparse data columns. The candidate
uses one decoder thread per stream, unchanged decoder format/quality
controls, and no Dataset decoder cache. The three-camera point read
consumes about 5.9 ms process CPU for AV1 and 5.7 ms for H.264,
overlapping on roughly 2.2 effective cores. Full-episode iteration
remains roughly one core. The initial comparison table below is
retained as historical pre-fix evidence; these newer numbers supersede
its AV1 point-read regression.

**Correction — current uncommitted coroutine-only Dataset:** The
2.62/2.60 ms point-read results above used `std::async` threads launched
per Dataset read. That implementation was rejected. Dataset now starts
all selected column reads with the generic core `utils::when_all()`
coroutine primitive. On the same Release fixtures, point reads take
**5.17 ms AV1** and **5.34 ms H.264**, at approximately **100% process
CPU**. Full-episode reads take **197.8 ms AV1** and **206.3 ms H.264**.
The GStreamer direct decoder calls `gst_pad_push()` synchronously; it
does not use the GStreamer queue or pump used for encoding, so
coroutine fan-out does not itself yield multicore CPU execution.
Those execution-policy choices belong to the backend, not Dataset.
Do not present the old threaded results as performance of this revision.

- **Scalar RGB conversion:** matched full-quality native sampling found approximately 34% of stacks in scalar I420→RGB conversion and 38% in dav1d decoding (836 samples; inclusive estimates). The SDK video library lacked ORC. The companion now builds the same unpatched upstream GStreamer 1.28.9 video library with ORC enabled, plus ORC 0.4.44, from checksum-pinned official archives. A controlled diagnostic batch dropped from approximately 311 ms to 196 ms while preserving eager schema RGB. Final acceptance tables use independently rerun batches.
- **Throwaway codec initialization:** factory selection formerly instantiated a candidate decoder, transitioned it READY→NULL, destroyed it, and then created the actual pipeline. Selection now uses registry ranks, caps and device eligibility, loading the chosen plugin feature without constructing a probe element. Ranked matching stops at the first usable candidate instead of allocating complete matching lists. No pipeline/decoder cache was added across dataset handles.
- **Fresh pipeline work:** compatible encoded streams skip redundant parsers; encoders that accept the original input avoid a redundant converter; H.264/H.265 parsers remain when the encoder cannot directly emit required MP4 packet caps. The backend's own known-deferred scheduler skips a redundant validation dispatch; custom schedulers retain validation. GStreamer's default task pool reuses threads; it is not one new OS thread per dispatch.
- **Point and container overhead:** Python exact point reads call the existing native row API directly. MP4 EOF state tracks short reads and clears on seek/write, removing repeated filesystem-size calls without assuming file size is immutable.
- **Residual short paths:** post-warmup cProfile attributed about 465/512 ms over 100 materialized point reads to native selection/read work, versus approximately 3 ms JSON and 2 ms NumPy. Before the final short-circuit cleanup, Callgrind attributed 5.42% of native point-read instructions inclusively to factory selection and 4.70% to factory-list discovery. For single-frame encode, x264 was about 45.6% inclusive instructions and encoder initialization about 19.8%. These are overlapping instruction shares, **not wall-time percentages**. The final post-cleanup profile still attributes 5.25% inclusively to selection, 4.72% to factory-list discovery, and 9.56% to caps intersection. GStreamer negotiation/event processing remains visible. Profiles include the surrounding loop, validation and teardown; they do not partition the timed interval. The remaining latency gap is not proved unavoidable.

Encoder format options bridge explicit caller input; GStreamer negotiates intermediate formats. There are no forced intermediate RGB/I420/NV12 caps. Final decoder caps respect the schema eagerly. Planar images retain their native format and reject a single packed tensor view instead of silently converting on demand. CUDA-capable nvcodec output can retain device memory; general RTX/CUDA performance is deferred and has no published-v0 baseline.

## Jetson Orin NVENC

Target `nvidia@wr1-pc-0j.local`: Jetson AGX Orin Developer Kit, JetPack R36.5.0, existing MAXN power mode. No clock/power settings were changed. Builds use system GCC 11, a consistent Pixi Python 3.10/NumPy 1.26.1/GStreamer 1.28.9 SDK, and installed NVIDIA plugins via standard `GST_PLUGIN_PATH_1_0`. No LD_PRELOAD or LD_LIBRARY_PATH workaround is required. Existing remote workspaces are untouched; isolated work is under `/home/nvidia/tmp/mpds-p0-20261119`.

Fixes required for this path:

- Respect user nominal `encoder_options['framerate']` in raw caps and preserve exact rational terminal frame duration in MP4. Validate invalid durations before appending. No fabricated timestamp cadence or on-demand conversion.
- Enable the actual encoder's supported writable `copy-timestamp` property unless the caller explicitly overrides it. NVIDIA documents it for preserving input PTS. This corrected nonzero-origin/irregular timestamp failures. [NVIDIA discussion](https://forums.developer.nvidia.com/t/nvv4l2h264enc-h265enc-swapped-pts-when-input-pts-do-not-match-the-caps-framerate-follow-up-to-topic-257363/386401).
- Import and export both legacy and versioned DLPack capsules with retained ownership and no payload copies. NumPy 1.26 otherwise rejected `max_version` on input and versioned capsules on output.
- Restore GCC 11-compatible schema parsing; correctly disable GPAC LZMA using its supported configure switch; declare GPAC install byproducts in CMake; preserve the installed runtime search path. Python wheel extensions resolve the bundled core before SDK fallback paths. The companion manifest preloads backend libraries in dependency order, including the ORC video library.

Three native Jetson checks pass: RGB/gray NVENC, nonzero-origin dataset roundtrip/random seeks, and irregular rational timestamps. The public Python smoke passes 18 RGB frames, exact irregular PTS, independently CPU-decoded pixels and random seeks. Three legacy DLPack compatibility tests also pass against Orin's NumPy 1.26.1.

The benchmark writes three 800×600 RGB streams at 30 fps for two seconds (180 video frames), plus IMU/joints/status at 100 Hz (200 values per column), over 240 sparse rows. Inputs are generated before timing. Five full warmups precede seven measurements. Each includes create+write+close. After measurement, CPU decoding validates complete counts, exact sparse timeline, tensors/status, RGB schema, seeks and retained ownership. No v0 hardware comparison or cross-device ratio is made.

| Measured quantity | Median |
| --- | ---: |
| Create | 4.149 ms |
| Write all rows | 108.619 ms |
| Finalize | 35.828 ms |
| Create + write + finalize | 151.706 ms |
| Process CPU time | 563.711 ms |
| Per-iteration row-write p50 | 0.351 ms |
| Per-iteration row-write p95 | 1.148 ms |
| Aggregate video throughput | 1186.508 frames/s |


**B-frame limitation remains:** the optional `num-B-Frames=2`, reference-frames=2 diagnostic outputs 17/18 frames. A standalone GStreamer `videotestsrc → nvvidconv → nvv4l2h264enc → h264parse → filesink` followed by CPU decoding reproduces 17/18, with origin 0 and 440 ms and with `copy-timestamp` both true and false. This isolates the loss from MPDS container handling, but does not establish its driver-level cause. It remains an exposed failure; frames are not duplicated and caller settings are not silently changed. The validated workload explicitly requests B-frames=0.

## Validation and reproduction

Final local verification: **23 native CPU tests and 70 Python tests pass**, with native assertions enabled. This covers container I/O/timing, schema, RGB/gray and requested planar encoder formats, ownership, seeks, dataset concurrency and context device/lifetime isolation. The runtime wheel passes its 474-file manifest/layout validation and independent bundled AV1 decode probe. Actual loaded-library paths/hashes are recorded in raw results; accepted Python wheel runs use normal loading, without explicit native-library overrides or LD_PRELOAD.

Workers: [CPU reads](../tools/benchmark_pypi.py), [read matrix](../tools/benchmark_pypi_matrix.py), [CPU encoding](../tools/benchmark_cpu_encode.py), [encoding matrix](../tools/benchmark_cpu_encode_matrix.py), [Orin NVENC](../tools/benchmark_orin_nvenc.py). All reject zero warmups. Orin `--results` writes JSON separately from native plugin stdout.

```sh
.pixi/envs/default/bin/python tools/benchmark_pypi_matrix.py --warmup 5 --rounds 3
.pixi/envs/default/bin/python tools/benchmark_cpu_encode_matrix.py --warmup 5 --rounds 3
# On Orin, within the consistent SDK/vendor-plugin environment:
python benchmark_orin_nvenc.py --output nvenc.mp4 --results results.json --warmup 5 --iterations 7
```

Artifacts below are local and ignored by Git. Nothing is committed or published by this task.

- [Final raw CPU reads](../build/perf-fix/cpu-decode-first-match.jsonl), [CPU encodes](../build/perf-fix/cpu-encode-first-match.jsonl), [Orin measurements](../build/perf-fix/orin/nvenc-benchmark-final.json), [standalone B-frame reproduction](../build/perf-fix/orin/b2-direct-results.json).
- [Native test log](../build/perf-fix/p0-native-tests.log), [Python test log](../build/perf-fix/p0-python-tests.log), [Orin native/Python checks](../build/perf-fix/orin/p0-final-checks.log), [NumPy 1.26 compatibility checks](../build/perf-fix/orin/numpy-compat-tests.log).
- Native profiles: `cpu-matched.raw`, `cpu-auto-point.callgrind`, `cpu-encode.callgrind`; Python profile `cpu-point.pstats`. Final post-cleanup profile: `cpu-first-match-point.callgrind`. All under `build/perf-fix/`; profiling starts after warmups.

Artifact SHA-256:

| Artifact | SHA-256 |
| --- | --- |
| PyPI baseline wheel | `674eb5445790b56b281ddbb00c8d0aad46427ccb4c58bcfe684607f42caf494c` |
| Final x86 Python wheel | `1027e086845fe66426b61ccd40599042a11ce52f5c054c219c4aa46989d310a0` |
| Final x86 runtime wheel | `dd146247a514bf7c80a8214587bdd0a6d716322544a95e8bf92360a693658cd8` |
| Final x86 bundled core | `8568b344be6023864d6c7c703ef8e7cab13b67f18ad447ebc0e899afdb24e23e` |
| Orin Python wheel | `e855c9ea0edea92bb8f9ae06b3fe35f7e73ab2dfdba00ef87f6a9a6613bd5a28` |
| Orin bundled core | `10b61de60d0cfcf2825e54731d0ca47f9a5ef7c0a1a63edae865947aca8ecfb2` |

The final local core includes short-circuit automatic factory matching. Orin uses the separately hashed ARM wheel from immediately before that CPU selection cleanup; its measured explicit `nvv4l2h264enc` path does not call automatic selection. Raw results record the actual loaded binaries. Python wheel version strings alone are insufficient to distinguish these development rebuilds.

Fixture SHA-256: golden `119f8f89eccd61d6b8fbd748e6f011ecb37c8b97837fa9e98abbf661cc8d2216`; episode `2cf1904700108565fff4615c82ea361a0e90a1e937cba6417bdc8ead1f85ea63`. Orin generated input SHA-256 is in its results JSON.

