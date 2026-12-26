# MAGI-2 Preview on Ascend 950DT · BF16 RMSNorm and Ulysses overlap

[PR #12347](https://github.com/vllm-project/vllm-omni/pull/12347) · [Tested revision](https://github.com/qwq889/vllm-omni/commit/68cca87ad4db7ade6ab9d992041ae8bb5bc457cc) · [PR merge](https://github.com/qwq889/vllm-omni/commit/3fc5f5925aed66203f69817b2bd364546b20b9d9) · [Tree IDs](checks/revisions.json)

Both commits have the same Git tree `59d4ba4a9b4d2a9aae295e88969eadebb95fa9ac`. The run used vLLM 0.35.0, CANN 9.3.0, eager BF16, TP 1, Ulysses 4 and resident Transformer weights during denoising. The fixed [request](benchmark/request.json) generated a panda clip at seed 42 in 100 steps on 2026-12-25.

| Group | [Timing](benchmark/) · mean / median HTTP (s) | Mean reduction vs A | [Profile](profiling/) · eligible RMSNorm Casts per step | Second QKV exchange hidden | [Original video](videos/) |
|---|---:|---:|---:|---:|---|
| A · both off | 170.97 / 170.51 | — | 160 | — | [MP4](videos/timing/A/1.mp4) |
| B · BF16 RMSNorm | 167.53 / 166.63 | 2.01% | 0 | — | [MP4](videos/timing/B2/1.mp4) |
| C · Ulysses overlap | 169.88 / 169.14 | 0.64% | 160 | 79.19% | [MP4](videos/timing/C/1.mp4) |
| D · both on | 167.41 / 167.78 | 2.08% | 0 | 79.16% | [MP4](videos/timing/D/1.mp4) |

- **[Same-card timing](benchmark/README.md)** uses cards 3, 5, 6, 7. Each launch had one 100-step warm-up and five timed requests. B pools rounds 2 and 3 on these cards. The first round on different cards is excluded. The batches ran sequentially, so the small difference between D and B cannot establish a consistent incremental gain.
- **[Device traces](profiling/README.md)** use separate runs on cards 1, 2, 3, 4. One 11-step warm-up preceded each 100-step request. The [trace archive](profiling/traces.tar.xz) covers steps 41–50 on all four ranks in every configuration. The measurements are independent of the timed sample set.
- **[Video manifest](videos/manifest.csv)** covers 25 measured requests, four instrumented requests and five timing warm-ups. Every file matched A1 byte for byte. Only one input and one seed were tested.
- **[CPU test report](checks/overlap-cpu.xml)** contains 14 passing checks, including two-rank Gloo failure cases. Run `python -m pytest -q --noconftest -o addopts= tests/diffusion/models/magi2/test_npu_overlap.py` from the tested code checkout with its dependencies. The XML omits host and timestamp metadata. This is a targeted test run, not a full repository test.

## Verify this snapshot

Use a clean checkout with Python 3.11 and Git. No model or accelerator is needed to check the recorded results.

```bash
git clone --depth 1 --single-branch --branch bench-evidence/68cca87ad https://github.com/qwq889/vllm-omni.git magi2-evidence
cd magi2-evidence
python3 verify.py
```

The verifier checks the file digests, recomputes the timing and profiling summaries, verifies each recorded video and reads the test XML. Git can store identical video paths as one blob. For a single file, download [D1](videos/timing/D/1.mp4) and compare its SHA-256 with [the manifest](videos/manifest.csv). No split-file assembly is needed.

The request environment used `HCCL_CONNECT_TIMEOUT=600` and `HCCL_EXEC_TIMEOUT=600`. An earlier cold-start attempt outside the timed batches hit a 120-second HCCL timeout while the output rank staged text-encoder weights. The reruns also changed devices, so the timing data cannot isolate the cause of that failure.
