# MAGI-2 Preview on Ascend 950DT · BF16 RMSNorm and Ulysses overlap

[PR #12347](https://github.com/vllm-project/vllm-omni/pull/12347) · [Tested revision](https://github.com/qwq889/vllm-omni/commit/68cca87ad4db7ade6ab9d992041ae8bb5bc457cc) · [PR head](https://github.com/qwq889/vllm-omni/commit/3fc5f5925aed66203f69817b2bd364546b20b9d9)

## Evidence index

| Evidence | Key finding | Files |
|---|---|---|
| Performance | Both on vs. both off · mean HTTP latency −2.08%, mean engine time −2.25% | [Summary](benchmark/summary.csv) · [Requests](benchmark/samples.csv) |
| Memory | Both on vs. both off · sampled peak per worker +848 MiB | [Samples (CSV.gz)](benchmark/memory.csv.gz) |
| BF16 RMSNorm | RMSNorm only · 160 → 0 casts per rank per step. Eligible kernel time fell 73.32%. | [Profile summary](profiling/summary.csv) · [By rank](profiling/rank_summary.csv) |
| Ulysses overlap | Overlap only · FlashAttention covered 79.19% of the second QKV exchange. | [Method](profiling/README.md) · [Exported traces](profiling/traces.tar.xz) |
| Output accuracy | All 34 MP4s matched the first baseline file byte for byte, including audio, for this prompt and seed. | [SHA-256 manifest](videos/manifest.csv) |
| Original videos | 25 timed requests, 4 profiling runs and 5 warm-ups across A–D | [A–D videos](videos/README.md) |
| Regression tests | 14/14 CPU tests passed, including two-rank Gloo failure cases. | [JUnit report](checks/overlap-cpu.xml) |
| pre-commit | All 9 changed files on Windows · 21 hooks passed, 8 had no matching files, 0 failed | [Hook log](checks/pre-commit/pre-commit.log) · [File list and run details](checks/pre-commit/run.json) |
| Reproducibility | Tested commit 68cca87ad and PR head 3fc5f5925 have identical Git trees. | [Tree IDs](checks/revisions.json) · [Reproduction steps](benchmark/README.md) · [Verifier](verify.py) |

## Both off vs. both on

![Left, both off (A1). Right, BF16 RMSNorm and Ulysses overlap enabled (D1).](videos/A-vs-D.gif)

The 10-second GIF is silent and uses a reduced color palette. The table links to the original MP4s with audio. We compared the original files at a single prompt and seed.

| Group | Mean / median HTTP (s) | Mean reduction vs A | RMSNorm casts per rank per step | Second QKV exchange hidden | Original video |
|---|---:|---:|---:|---:|---|
| A · both off | 170.97 / 170.51 | — | 160 | — | [MP4](videos/timing/A/1.mp4) |
| B · BF16 RMSNorm | 167.53 / 166.63 | 2.01% | 0 | — | [MP4](videos/timing/B2/1.mp4) |
| C · Ulysses overlap | 169.88 / 169.14 | 0.64% | 160 | 79.19% | [MP4](videos/timing/C/1.mp4) |
| D · both on | 167.41 / 167.78 | 2.08% | 0 | 79.16% | [MP4](videos/timing/D/1.mp4) |

## How to interpret the results

The [panda request](benchmark/request.json) used seed 42, 448 × 256, 125 frames and 100 steps on 2026-12-25. The environment used vLLM 0.35.0, CANN 9.3.0, eager BF16, TP 1, Ulysses 4 and resident Transformer weights. The [launch settings](benchmark/flags.csv) kept mHC fusion and NormRoPE off.

- **Timing.** Cards 3, 5, 6 and 7 ran batches B2, B3, A, C and D in order. Each launch had one 100-step warm-up followed by five serial measurements. B pools rounds 2 and 3. The first round used different devices and is excluded. D averaged 0.12 s less than B but had a higher median. These samples do not establish a consistent advantage over B.
- **Profiling.** Separate runs on cards 1–4 used an 11-step warm-up per group. We captured steps 41–50 of one 100-step request per group on all four ranks. Each rank executed 80 eligible RMSNorm calls and 40 Attention calls per step. In C, the first FlashAttention kernel overlapped 11.73 ms of the second QKV exchange, covering 25.39% of all Attention communication time.
- **Regression tests.** Run `python -m pytest -q --noconftest -o addopts= tests/diffusion/models/magi2/test_npu_overlap.py` from the tested checkout with its dependencies. The XML covers this targeted suite and omits host and timestamp metadata.

- **Pre-commit.** On Windows, pre-commit 4.7.0 checked the nine files in the PR diff using a clean checkout of `68cca87ad`. The checkout had the same Git tree as the PR head. No hooks were explicitly skipped. The command exited with code 0 and left the working tree clean. To repeat the file-scoped check, run `python -m pre_commit run --color never --files $(git diff --name-only 23919002f 68cca87ad)` in that source checkout with both commits available. This run did not cover the full repository.

## Verify this snapshot

Use a clean checkout with Python 3.11 and Git. No model or accelerator is needed to check the recorded results.

```bash
git clone --depth 1 --single-branch --branch bench-evidence/68cca87ad https://github.com/qwq889/vllm-omni.git magi2-evidence
cd magi2-evidence
python3 verify.py
```

The verifier checks the file digests, recomputes the timing and profiling summaries, verifies each recorded video and reads the test XML. It also checks the pre-commit log against the run record and compares the Git revisions and tree IDs. Git can store identical video paths as one blob. To check one video, download the MP4 from the comparison table and compare its SHA-256 with the manifest in the evidence index. Each MP4 is a complete file.

The request environment used `HCCL_CONNECT_TIMEOUT=600` and `HCCL_EXEC_TIMEOUT=600`. An earlier cold-start attempt outside the timed batches hit a 120-second HCCL timeout while the output rank staged text-encoder weights. The reruns also changed devices, so the timing data cannot isolate the cause of that failure.
