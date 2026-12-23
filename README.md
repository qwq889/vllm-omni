# MAGI-2 Preview · Ascend 950DT · 2026-12-23

[PR #12347](https://github.com/vllm-project/vllm-omni/pull/12347) · [Benchmark revision](https://github.com/qwq889/vllm-omni/commit/e1c5075cbbf32192826a143fb716166df988c593) · [Flags](flags.json) · [Prompts](prompts.txt)

## Startup and operator checks · 573ece293

[AllGather DLO configuration checks, single-NPU PRE/POST parity, logs and verification](validation-573ece293/README.md)

## Performance applicability

[Complete Git diff, AST check and reproduction](performance-scope/README.md) · Measurements at e1c5075cb apply to the same warmed resident configuration at 573ece293. No new timing run.

## Human A/V review

[Three anonymous submissions, correction history and paired analysis](human-review/README.md) · All on preferred 3 times, tied 5 times and all off preferred once. Corrected overall means were 4.593 vs 4.556 out of 5.

## Preliminary model review

[15 distinct videos, model scores and objective audio checks](model-review/README.md) · The model scored sampled frames only. The human ratings above were collected separately.

## Numerical and safety checks

[38334762b results, FP64 attribution and replay instructions](accuracy-38334762b/README.md) · [Three-scene operator and audio/video results](scenes-38334762b/README.md). All performance figures use e1c5075cb.

## Linux pre-commit comparison

[Logs, file lists and verification](linux-precommit/README.md) · Previous revision 5b683d2a9 and upstream d3243b4be each had 24 passes and the same five failing hooks. The 15-file PR run had 21 passes, eight no-match skips and zero failures.

## Original outputs

Each file is the original generated MP4 with its stereo audio, before scaling or composition. Open or download each clip directly. The panda row uses the first measured request in each group. A0 has identical bytes to A. The profiled A and G outputs also match their respective originals. City is the rainy tram and sea is the rocky coast. The G city and sea clips are additional instrumented runs of 38334762b. The other 19 clips are from e1c5075cb.

| Prompt | A · off | B · PRE | C · POST | D · Sinkhorn | E · BF16 RMSNorm | F · overlap | G · all five |
|---|---|---|---|---|---|---|---|
| panda | [MP4](originals/A/panda.mp4) · [SHA-256](videos/A/panda.sha256) | [MP4](originals/B/panda.mp4) · [SHA-256](videos/B/panda.sha256) | [MP4](originals/C/panda.mp4) · [SHA-256](videos/C/panda.sha256) | [MP4](originals/D/panda.mp4) · [SHA-256](videos/D/panda.sha256) | [MP4](originals/E/panda.mp4) · [SHA-256](videos/E/panda.sha256) | [MP4](originals/F/panda.mp4) · [SHA-256](videos/F/panda.sha256) | [MP4](originals/G/panda.mp4) · [SHA-256](videos/G/panda.sha256) |
| city | [MP4](originals/A/city.mp4) · [SHA-256](videos/A/city.sha256) | [MP4](originals/B/city.mp4) · [SHA-256](videos/B/city.sha256) | [MP4](originals/C/city.mp4) · [SHA-256](videos/C/city.sha256) | [MP4](originals/D/city.mp4) · [SHA-256](videos/D/city.sha256) | [MP4](originals/E/city.mp4) · [SHA-256](videos/E/city.sha256) | [MP4](originals/F/city.mp4) · [SHA-256](videos/F/city.sha256) | [MP4](originals/G/city.mp4) · [SHA-256](scenes-38334762b/media.sha256) |
| sea | [MP4](originals/A/sea.mp4) · [SHA-256](videos/A/sea.sha256) | [MP4](originals/B/sea.mp4) · [SHA-256](videos/B/sea.sha256) | [MP4](originals/C/sea.mp4) · [SHA-256](videos/C/sea.sha256) | [MP4](originals/D/sea.mp4) · [SHA-256](videos/D/sea.sha256) | [MP4](originals/E/sea.mp4) · [SHA-256](videos/E/sea.sha256) | [MP4](originals/F/sea.mp4) · [SHA-256](videos/F/sea.sha256) | [MP4](originals/G/sea.mp4) · [SHA-256](scenes-38334762b/media.sha256) |

All clips use seed 42, 100 steps, 448×256, 125 frames at 12.5 fps and 10 seconds of 44.1 kHz stereo. [Prompts](prompts.txt) · [Settings](flags.json) · [Benchmark code](https://github.com/qwq889/vllm-omni/commit/e1c5075cbbf32192826a143fb716166df988c593). See the comparisons below for synchronized views.

## Side-by-side videos

[Watch or download the 60-second reel](comparisons/00-MAGI2-comparisons.mp4). Each link below opens a separate 10-second MP4. Use Download raw file if the browser does not preview MP4s.

| Reel start | Left / right | Enabled on the right |
|---|---|---|
| 00:00 | A0 / G | [All five](comparisons/01-Off-vs-All-on.mp4) |
| 00:10 | A / B | [mHC PRE](comparisons/02-Off-vs-PRE.mp4) |
| 00:20 | A / C | [mHC POST](comparisons/03-Off-vs-POST.mp4) |
| 00:30 | A / D | [Sinkhorn](comparisons/04-Off-vs-Sinkhorn.mp4) |
| 00:40 | A / E | [BF16 RMSNorm](comparisons/05-Off-vs-RMSNorm-BF16.mp4) |
| 00:50 | A / F | [Ulysses overlap](comparisons/06-Off-vs-OVL.mp4) |

The left pane always has all five options off. Only the first pair enables all five on the right. Each remaining pair enables one option. A0 and A have identical panda MP4s. Track 1 is the left audio (default), track 2 the right. The six clips copy the original audio tracks and the reel uses re-encoded AAC. The 125 frames per pair are aligned and scaled 2× with labels outside the source frames. Use the original MP4s for numerical comparisons. E and F each matched A byte for byte before compositing. The split screens illustrate output differences at equal playback speed, not generation speed.

## Reproduce the analysis

Run `python3 verify.py` from the checkout with Python 3.10+ and assertions enabled. It checks SHA-256 digests, reassembles 19 MP4s from 13 distinct bitstreams, verifies timed outputs against their digests, recomputes timing summaries and checks per-layer overlap and kernel counts. Repeated identical outputs share one set of parts. Open `out/<group>/<scene>.mp4` and `profile/OVL.html` locally. No external resources are required. Optionally run `python3 quality.py` with NumPy and FFmpeg for signal comparisons, and `cd profile && python3 stats.py A G` for device summaries.

- [A–F requests](single.csv), [F2/A2 repeat](paired.csv), [A0/G requests](combined.csv). A0 is labelled off and G on in the combined run. Order B/C/D/E/F/A, then F2/A2 for the repeat. Combined run order off/on. Only numbered panda requests count. No run was discarded as an outlier. HTTP includes packaging. Engine uses OmniTiming. Sampled npu-smi peaks may miss short transients.
- [Separate 11-step probes](probe11.csv), [decoded media](media.csv), [A–F quality](quality-single.csv), [A0/G quality](quality-combined.csv). Each numbered quality row uses its matching baseline. RGB PSNR uses all decoded RGB24 samples, SSIM uses FFmpeg gbrp and audio SNR uses the first ten seconds of 44.1 kHz stereo. A0 and A have identical panda bytes.
- [Profile statistics](stats.csv), [capture hook](instrumentation.py), [device database extractor](parse.py), [aggregation](stats.py). The public data contains relative device intervals and per-rank CSVs. Raw profiler databases and private service logs stay local. In the extracted profile, each rank has steps, ops, scopes, layers, timeline and events CSVs. Time units are ms except timeline and events (µs). The timeline uses each attention entry as its origin. Compute interval unions and HCCL interval unions avoid double counting. The viewer shows all 1,600 matched layer pairs.
- Profiled HTTP / engine seconds were 179.963 / 179.45 for A and 165.131 / 164.71 for G. Instrumentation synchronizes at window boundaries. The final forward ends before its vote. The ten-forward window covers nine intervening votes. Profiled data is excluded from uninstrumented latency summaries.

### Four-NPU results · `e1c5075cb`

**All five enabled reduced mean HTTP latency by 6.96% (170.216 → 158.372 s) and mean engine time by 7.07% (169.780 → 157.772 s)** in the matched A0/G runs. Peak sampled memory increased by 828 MiB per device. These results apply to one fixed input and stack.

Four Ascend 950DTs, TP1/SP4, eager, CANN 9.3.0, vLLM 0.35.0, torch 2.13.0+cpu, torch-npu 2.13.0.post1+dev20261216. Unpatched PR tree, `MAGI2_NORM_ROPE=0`. Fresh server per configuration, serial 100-step panda requests, seed 42, 448×256, 125 frames at 12.5 fps. Warmups and profiling excluded. Peak is the largest sampled per-device process footprint across measured requests.

#### Unprofiled ablations

Compare B–F with A on devices 0/1/2/3, F2 with A2 in the repeat, and G with A0 on 0/4/5/6. A7/F7 pool the original five and two repeat requests per configuration. A0/G used a 100-step warmup, the other runs used 11 steps. Positive values mean lower HTTP latency relative to the corresponding baseline.

| Run | Enabled | n | HTTP mean / P50 / max (s) | Mean / P50 reduction | Engine mean / P50 / max (s) | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| A | Off | 5 | 170.194 / 169.584 / 173.499 | — | 169.744 / 169.170 / 173.010 | 81,962 |
| B | PRE | 5 | 168.314 / 166.700 / 173.802 | +1.11% / +1.70% | 167.444 / 166.200 / 172.960 | 82,002 |
| C | POST | 5 | 167.515 / 167.056 / 169.613 | +1.57% / +1.49% | 167.060 / 166.620 / 169.170 | 81,562 |
| D | Sinkhorn | 5 | 169.560 / 165.896 / 181.873 | +0.37% / +2.17% | 169.206 / 165.550 / 181.520 | 81,963 |
| E | BF16 RMSNorm | 5 | 169.056 / 169.133 / 170.252 | +0.67% / +0.27% | 168.468 / 168.740 / 169.370 | 81,862 |
| F | OVL | 5 | 171.508 / 168.907 / 177.772 | -0.77% / +0.40% | 170.812 / 168.390 / 177.210 | 82,690 |
| A2 | Off | 2 | 170.860 / 170.860 / 171.846 | — | 170.300 / 170.300 / 171.300 | 81,866 |
| F2 | OVL | 2 | 168.611 / 168.611 / 168.856 | +1.32% / +1.32% | 168.110 / 168.110 / 168.370 | 82,634 |
| A7 | Off | 7 | 170.385 / 169.717 / 173.499 | — | 169.903 / 169.300 / 173.010 | 81,962 |
| F7 | OVL | 7 | 170.680 / 168.856 / 177.772 | -0.17% / +0.51% | 170.040 / 168.370 / 177.210 | 82,690 |
| A0 | Off | 5 | 170.216 / 168.953 / 173.726 | — | 169.780 / 168.480 / 173.280 | 81,842 |
| G | All | 5 | 158.372 / 157.925 / 161.918 | +6.96% / +6.53% | 157.772 / 157.410 / 161.390 | 82,670 |

POST had the largest single-switch mean reduction. Sinkhorn had the largest median reduction and one 181.873 s request, retained in the mean. OVL alone changed direction between rounds. Its pooled mean was 0.17% slower and P50 was 0.51% faster. **The standalone OVL latency benefit is inconclusive.** The small sequential samples do not establish statistical significance.

#### Device profiling · A vs G

Separate 100-step requests on devices 0/1/2/3 after 11 warmup steps. NPU Level1 captured transformer forwards 41–50 on every rank. Mean forward duration fell from 1,552.19 to 1,415.52 ms (8.80%). Compute kernel count fell from 17,085.5 to 7,397.5 per rank per step. Instrumentation adds overhead, so the unprofiled runs above determine request latency.

| Scope | A (ms) | G (ms) | Reduction | G per rank per step |
|---|---:|---:|---:|---|
| PRE | 59.364 | 23.901 | 59.74% | 72 × MhcPre |
| POST | 37.881 | 12.495 | 67.02% | 80 × MhcPost |
| Sinkhorn | 37.853 | 4.900 | 87.05% | 80 × MhcSinkhorn |
| BF16 RMSNorm | 12.527 | 3.348 | 73.28% | 80 calls, Cast 160 → 0 |
| Ulysses + FA | 195.139 | 181.965 | 6.75% | 40 attention calls, 80 FA kernels |

The first four rows sum compute kernel times in the corresponding scopes. PRE covers eligible single-modality branches. Sinkhorn includes transposes and device checks, excluding the post-forward rank vote. The last row measures elapsed attention time. PRE moves some gating work, and these A/G deltas cannot be added or attributed to individual switches in isolation.

**OVL.** All 1,600 G attention calls (4 ranks × 10 steps × 40 layers) overlapped the second QKV exchange with the first FA kernel, compared with zero in A. The intersection was **11.708 ms per rank per step**, covering **79.33%** of the second exchange (14.758 ms) and 26.33% of Ulysses communication. All four ranks validated the layout without fallback. Each rank recorded 800 CCU exchanges.

HCCL intervals inside Ulysses only (excluding MoE) totaled 44.200 → 44.462 ms. FA kernels took 136.713 → 137.786 ms. Communication outside FA fell from 44.200 to 32.754 ms. HCCL intervals include waits. Overlap duration does not directly measure net savings.

#### Output checks

Each configuration reproduced its own panda MP4 across the five runs. Profiled A and G also matched their respective unprofiled outputs byte for byte. BF16 RMSNorm alone and OVL alone matched A across panda, rainy tram and sea. PRE, POST and Sinkhorn individually changed outputs. For G vs A0 on panda, RGB PSNR was 17.25 dB, SSIM 0.6113 and audio SNR 6.78 dB. These signal metrics do not establish perceptual equivalence. This historical benchmark used panda for G. See the [separate three-scene replay](scenes-38334762b/README.md) for the expanded comparison.
