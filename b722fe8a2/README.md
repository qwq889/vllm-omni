# MAGI-2 · per-forward Sinkhorn check · 2026-12-19

Code [b722fe8a2](https://github.com/qwq889/vllm-omni/commit/b722fe8a2249f5fc602f01b7d306c1cdf20597d0) on top of `4e8dd9b4d`. The tested three-file diff matches the commit exactly (SHA-256 `4c1db101747cc6bab41f1bce98f6075c24e2d9da43581832c0b80a1a5420e3b1`). The same local 13-file vLLM 0.32 compatibility patch was also applied in both arms. See [file fingerprints](../compatibility.sha256). The patch itself is private, so the installed wheel may need adaptation. 4 × Ascend 950DT (0, 2, 4, 6), TP1/SP4, CANN 9.3.0, torch 2.10.0, torch_npu 2.10.0.post4, Python 3.11.6.

## Measurements

| Mode | Five HTTP times (s) | Mean | Median | Sample SD | Engine mean | Client minus engine | Sampled peak HBM (MiB), 0 / 2 / 4 / 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| on | 160.118, 156.660, 156.253, 156.001, 159.177 | 157.642 | 156.660 | 1.876 | 157.170 | 0.472 | 88098 / 87667 / 87608 / 87611 |
| off | 171.011, 167.623, 166.239, 166.430, 166.671 | 167.595 | 166.671 | 1.983 | 167.060 | 0.535 | 86751 / 86086 / 86186 / 86087 |

Mean latency reduction was 5.939% for all eight settings together. The single engine stage is timed by OmniTiming. Client time includes transfer and overhead. Memory is device-wide npu-smi usage sampled during each timed request, using second-resolution starts and curl time_total. Samples can miss short peaks. Fresh servers ran sequentially, on then off. An earlier launch was interrupted during warmup by a host restart. All ten timings come from the subsequent complete run. The worker environment records configuration, not kernel hit counts.

All five outputs per arm are identical. The on MP4 matches the archived 13f083b6b head_on output. Off matches the archived head_off output. See [comparison](comparison.txt). This one prompt and seed cannot establish finite-value accuracy for zero damping. The per-forward check rejects NaN/Inf before prediction consumption. It does not test small denominators.

## Reproduce

From this branch's root, run `python3 reassemble.py` then `python3 b722fe8a2/verify.py` with NumPy and FFmpeg installed. The new files share identical 80 KiB chunks with earlier runs. Each directory also has a per-part SHA-256 manifest for use with `sha256sum -c b722fe8a2/on/parts.sha256` or its off counterpart.

In the prepared Ascend environment with the candidate installed, set MODEL_PATH, run `bash b722fe8a2/serve.sh on`, then in another shell run `bash request.sh 11 /dev/null` and `for i in 1 2 3 4 5; do bash request.sh 100 "on_$i.mp4"; done`. Restart with off and repeat. Workload is seed 42, 448×256, 125 frames, 12.5 fps, 100 steps, concurrency one.

89 tests passed with 15 warnings in 161.66 s. Run in the source checkout with a free NPU visible.

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m pytest -v tests/diffusion/models/magi2/test_{npu_layers,mhc_fast_path_guards,npu_attention,native_packing,pipeline_magi2,native_dlo_allgather}.py --tb=short
```

## Failure injection

In a separate source checkout of b722fe8a2, run [inject.py](inject.py) from the code root. Launch the all-on service using this checkout and send one 11-step request. The script raises a simulated torch.OutOfMemoryError on rank 2 after undispatch. [Worker settings](fault-flags.json) and [filtered events](hccl-sinkhorn.txt) document the test. The three peers entered the vote, worker 2 exited with code 70 and the HTTP request returned 500 about 11 s after injection. Restart the service after worker failure. The 60 s timer is armed only on an exception and requires Python to run. No native HCCL stall was injected. The timed runs used uninstrumented code.
