# [Latest measurements · 5263ead2d · input packing failure and Sinkhorn ablation](5263ead2d/README.md)

# [Previous measurements · b722fe8a2 · distributed failure handling](b722fe8a2/README.md)

# [Previous measurements · 7bf5f3820 · per-forward Sinkhorn check](7bf5f3820/README.md)

The results below cover the earlier dynamic guard at `590f0193b`.

# MAGI-2 on Ascend 950DT · 2026-12-18

Code [590f0193b](https://github.com/qwq889/vllm-omni/commit/590f0193b0759607e3e3ea5eda6c26598be60196) · 4 cards (0, 3, 5, 7), TP1/SP4, eager execution. CANN 9.3.0, torch 2.10.0, torch_npu 2.10.0.post4, Python 3.11.6. Both arms used the same local vLLM 0.32 compatibility changes. `compatibility.sha256` records the uncommitted diff digest and 13 file digests. The private patch itself is excluded, so a clean checkout with that wheel may need local adaptation.

## Measured requests

| Settings | HTTP wall time per request (s) | Mean | Median | Sample SD | Sampled peak MiB per card (0 / 3 / 5 / 7) |
| --- | --- | ---: | ---: | ---: | --- |
| on | 170.521, 173.354, 169.669, 167.391, 165.399 | 169.267 | 169.669 | 3.038 | 87749 / 87181 / 87204 / 87205 |
| off | 169.772, 173.581, 169.189, 169.457, 169.211 | 170.242 | 169.457 | 1.881 | 86758 / 86155 / 86182 / 86090 |

Mean latency reduction, 100 × (1 − on/off), was 0.573%. Negative means slower. One prompt and seed, sequential groups (on first), five requests per group. These are descriptive timings for this setup. Sampled total device memory from npu-smi can miss short peaks. Take the maximum for each card within the measured windows, from each client start timestamp (second resolution) through that time plus curl time_total. The CSV normalizes the first device index to 0.

## Reproduce and inspect

1. Clone this evidence branch and run `python3 reassemble.py` at its root. It concatenates numbered chunks under `parts/<SHA-256>`, verifies each digest and recreates the MP4s beside their checksum files. All five outputs within each arm hashed identically, so one complete MP4 per arm is stored. The earlier `4db86cc95` pair predates the restored guard.
2. In the Ascend environment with the code revision installed and model weights available, set `MODEL_PATH` and run `bash serve.sh on`. In a separate terminal run `bash request.sh 11 /dev/null`, then `for i in 1 2 3 4 5; do bash request.sh 100 "on_$i.mp4"; done`. Stop this server and repeat with `off` on the same idle cards. The scripts omit machine-specific environment setup.
3. See `590f0193b/client.log`, `hbm.csv`, `summary.json`, `comparison.txt` and the two configuration directories. Each includes launch flags, a snapshot of the eight settings in each worker, and selected server records. Enabled settings do not count kernel dispatches. Sinkhorn may use eager normalization per local batch. The optional overlap check can disable overlap for a layout.
4. Run `python3 verify.py` after reassembly to check the per-request hashes and timing summaries and recalculate RGB24 PSNR with FFmpeg and NumPy. The all-eight output under `4db86cc95` is byte-identical to the historical unguarded reference. The earlier guarded control and historical OFF hashes are recorded for comparison.

## Regression tests

`tests.log` lists all 47 passes. Run the following in the code checkout with a free Ascend device visible.

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m pytest -v tests/diffusion/models/magi2/test_{npu_layers,npu_attention,mhc_fast_path_guards,native_dlo_allgather}.py
```

Distributed fault injection used CPU/Gloo with a shortened watchdog. The four-card video requests exercised normal HCCL operation only.
