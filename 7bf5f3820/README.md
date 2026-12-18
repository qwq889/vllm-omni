# MAGI-2 · per-forward Sinkhorn check · 2026-12-18

Code [7bf5f3820](https://github.com/qwq889/vllm-omni/commit/7bf5f3820b2c3340ab2a0639068604143041139b) on top of `590f0193b`. The tested eight-file diff matches the commit exactly (SHA-256 `79eac42a9d9fea9094305212a4dd1e0ca049a3c15b1b691b0beadaa03fe9d85c`). The same local 13-file vLLM 0.32 compatibility patch was also applied in both arms. See [file fingerprints](../compatibility.sha256). The patch itself is private, so the installed wheel may need adaptation. 4 × Ascend 950DT (0, 2, 4, 6), TP1/SP4, CANN 9.3.0, torch 2.10.0, torch_npu 2.10.0.post4, Python 3.11.6.

## Measurements

| Mode | Five HTTP times (s) | Mean | Median | Sample SD | Engine mean | Client minus engine | Sampled peak HBM (MiB), 0 / 2 / 4 / 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| on | 158.480, 159.734, 159.653, 160.371, 159.250 | 159.498 | 159.653 | 0.696 | 159.168 | 0.330 | 88074 / 87669 / 87487 / 87549 |
| off | 170.837, 165.801, 165.414, 165.668, 165.414 | 166.627 | 165.668 | 2.359 | 166.124 | 0.503 | 86757 / 86095 / 86192 / 86094 |

Mean latency reduction was 4.279% for all eight settings together. The single engine stage is timed by OmniTiming. Client time includes transfer and overhead. Memory is device-wide npu-smi usage sampled during each timed request, using second-resolution starts and curl time_total. Samples can miss short peaks. Fresh servers ran sequentially, on then off. Two earlier launches on different card sets failed during prompt broadcast (HcclBroadcast, AICPU) before any measured request. They are excluded. The worker environment records configuration, not kernel hit counts.

All five outputs per arm are identical. The on MP4 matches the archived 13f083b6b head_on output. Off matches the archived head_off output. See [comparison](comparison.txt). This one prompt and seed cannot establish finite-value accuracy for zero damping. The per-forward check rejects NaN/Inf before prediction consumption. It does not test small denominators.

## Reproduce

From this branch's root, run `python3 reassemble.py` then `python3 7bf5f3820/verify.py` with NumPy and FFmpeg installed. The new files share identical 80 KiB chunks with earlier runs. Each directory also has a per-part SHA-256 manifest for use with `sha256sum -c 7bf5f3820/on/parts.sha256` or its off counterpart.

In the prepared Ascend environment with the candidate installed, set MODEL_PATH, run `bash 7bf5f3820/serve.sh on`, then in another shell run `bash request.sh 11 /dev/null` and `for i in 1 2 3 4 5; do bash request.sh 100 "on_$i.mp4"; done`. Restart with off and repeat. Workload is seed 42, 448×256, 125 frames, 12.5 fps, 100 steps, concurrency one.

84 tests passed with 15 warnings. Run in the source checkout with a free NPU visible.

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m pytest -v tests/diffusion/models/magi2/test_{npu_layers,mhc_fast_path_guards,npu_attention,native_packing,pipeline_magi2,native_dlo_allgather}.py --tb=short
```

The isolated four-rank HCCL test covers Sinkhorn invalid values. OVL exchange stall, reference exception, vote failure and mismatch tests used CPU/Gloo. No native HCCL hang was injected.
