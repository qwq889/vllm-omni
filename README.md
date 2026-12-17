# MAGI-2 NPU benchmark evidence bundle (2026-12-17)

Raw evidence for [vllm-project/vllm-omni PR #12347](https://github.com/vllm-project/vllm-omni/pull/12347)
(branch `feat/magi2-features-minimal`). Three measurement groups on identical hardware, topology,
prompt and decoding settings, with per-run end-to-end latency, raw output videos and full
environment/revision snapshots.

## Groups

| group | revision | switches | runs (n) |
| --- | --- | --- | --- |
| `base/` | `aea2647e` (upstream `main`, before any change in this PR) **plus a local 13-file vLLM-0.32 compatibility patch** (uncommitted local files, required to boot this preview checkout against the installed vLLM 0.32 wheel; **not part of the PR** — disclosed per `base/git_info.txt`) | switches do not exist at this revision | 20 |
| `head_off/` | `13f083b6b` (benchmark head of this PR's branch) | all switches off | 8 |
| `head_on/` | `13f083b6b` | the six feature switches enabled (the bf16 `npu_rms_norm` input path was unconditional at this revision and active in **both** head groups; it is now opt-in `MAGI2_NPU_RMS_NORM_BF16`) | 10 |

The headline on/off comparison (`head_on` vs `head_off`) is same-revision, toggle-only and therefore
unaffected by the base disclosure above.

## Environment

- 4x Ascend 950DT (devices 0,3,5,7; single request per run, TP over 4 cards)
- CANN 9.3.0 toolkit (see `launch.sh`), torch 2.10.0, torch_npu 2.10.0.post4, Python 3.11.6
- Prompt/seed 42, 100 diffusion steps, 448x256 output, 125 frames @ 12.5 fps (H.264 mp4)
- 2 warmup requests per group before any measured run (see `bench.log` lines "预热 1/2 / 预热 2/2")
- `launch.sh`, `env.txt`, `npu_start.txt`, `git_info.txt` and `serve.log` are verbatim operational
  copies (internal paths and notes included on purpose; treat them as receipts, not documentation)

## Results (per-run e2e latency, from `timing.log` / `summary.txt`)

| group | n | mean | median | stdev |
| --- | --- | --- | --- | --- |
| base | 20 | 169.1 s | 168.3 s | 4.23 s |
| head_off | 8 | 166.8 s | 166.7 s | 0.30 s |
| head_on | 10 | 157.6 s | 157.4 s | 1.21 s |

- head_on vs head_off: **-5.5%** mean (-5.6% median) — net effect of the switches
- head_off vs base: -1.4% mean (-1.0% median) — within run-to-run variance
- `phase_status.txt` marks head_on "OK(early-stop)": the convergence guard (stdev <= 3 s) stopped
  the group after 10 completed runs; no run was truncated (see `bench.log`)

## Determinism / bit-exactness

- Every `base/` run and every `head_off/` run produced the same output file:
  sha256 `62b6611269b10b786831762282598c48dbc6322d0300f8cd2d223ef4d63bc357` (all 28 files).
- Every `head_on/` run produced sha256 `4516c9dc...` (constant across runs and across days).
- Full 64-hex-digit digests: `sha256sums.txt` (verify with `sha256sum -c sha256sums.txt`).
- `psnr_results.txt` (regenerable via `psnr_check.py`): decoding 125 RGB frames per side,
  all 8 base-vs-head_off pairs are **bit-identical** (PSNR = inf); all 10 base-vs-head_on pairs
  differ by a constant **21.32 dB** — the expected chaotic divergence of a 100-step diffusion
  sampler under a -1e-7-scale kernel change, not a precision regression.

## Files

```
README.md            this file
summary.txt          per-group latency statistics
bench.log            full run log (service start, canary, warmup, per-run e2e + short sha)
phase_status.txt     per-group completion status
sha256sums.txt       full sha256 over all 38 output mp4s (sha256sum -c compatible)
psnr_check.py        PSNR recomputation script (numpy + any ffmpeg binary)
psnr_results.txt     recomputation output (2026-12-17, imageio_ffmpeg v9.0.2)
pixel_diff/          1:1 pixel-difference video, base vs head_on (run #1)
base/ head_off/ head_on/
    run_N.mp4        raw request output for run N
    timing.log       per-run http status, e2e seconds, byte size, short sha
    serve.log        full vLLM-Omni service log for the group
    launch.sh        exact launch command and environment
    env.txt          exported environment of the serving process
    npu_start.txt    npu-smi snapshot before the first run
    git_info.txt     checked-out revision of the serving checkout
```
