# MAGI-2 · four Ascend 950DT devices · 2026-12-19

[Measured commit](https://github.com/qwq889/vllm-omni/commit/5263ead2d72e5c5725a0802788530b06b05a9aad) after b722fe8a2. See [protocol and prompts](protocol.md), [worker checks and timings](summary.json), [client responses](client.log), [HBM samples](hbm.csv) and [signal metrics](quality.json). A is all off, B has all settings except Sinkhorn, C has all eight enabled. Each B and C worker differs only in MAGI2_NPU_MHC_SINKHORN. The B/C comparison includes the per-forward finite check. It measures the path as a whole, including any fallback.

## Performance

| Time (s) | Mode | Mean | P50 | P100 | Sample SD |
| --- | --- | --- | --- | --- | --- |
| HTTP | A | 168.07 | 166.74 | 171.64 | 2.52 |
| HTTP | B | 163.37 | 162.92 | 165.90 | 1.74 |
| HTTP | C | 160.09 | 160.53 | 160.86 | 0.92 |
| Engine | A | 167.61 | 166.27 | 171.19 | 2.51 |
| Engine | B | 162.94 | 162.51 | 165.50 | 1.80 |
| Engine | C | 159.78 | 160.24 | 160.54 | 0.92 |
| HTTP minus engine | A | 0.46 | 0.46 | 0.49 | 0.03 |
| HTTP minus engine | B | 0.43 | 0.40 | 0.58 | 0.08 |
| HTTP minus engine | C | 0.31 | 0.31 | 0.33 | 0.02 |

| Sampled HBM (MiB) | 0 | 2 | 4 | 6 |
| --- | --- | --- | --- | --- |
| A | 86758 | 86086 | 86186 | 86086 |
| B | 88001 | 87675 | 87615 | 87559 |
| C | 88101 | 87668 | 87606 | 87591 |

Panda only, n=5 in each mode. Exclude warmup. Engine comes from the diffusion stage in OmniTiming. The gap is HTTP minus engine per request. HBM samples are device-wide and can miss short peaks. A → C reduced mean latency by 4.75%. B → C reduced it by 2.01% (3.281 s). Block means follow B1 163.871, C1 160.217, A 168.066, C2 159.898, B2 162.619 seconds. This short run cannot isolate machine load or support a general speedup claim. See each block's .flags.json and .log for checked worker settings and filtered server lines. Worker settings do not count individual kernel hits.

## Signal comparison

| Prompt | Pair | RGB PSNR (dB) | SSIM | Audio SNR (dB) | Δ RMS (dB) | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| panda | AB | 20.04 | 0.8483 | 8.44 | 0.09 | False |
| panda | AC | 21.32 | 0.8941 | 7.85 | 0.06 | False |
| panda | BC | 24.16 | 0.9126 | 15.56 | -0.03 | False |
| city | AB | 17.87 | 0.7153 | 10.03 | 0.04 | False |
| city | AC | 16.02 | 0.6083 | 5.16 | -0.21 | False |
| city | BC | 16.52 | 0.6381 | 5.00 | -0.24 | False |
| sea | AB | 25.35 | 0.9544 | 19.55 | 0.03 | False |
| sea | AC | 26.70 | 0.9595 | 22.16 | -0.03 | False |
| sea | BC | 23.21 | 0.9389 | 19.06 | -0.06 | False |

The first letter is the reference. Video uses decoded RGB24 PSNR and FFmpeg SSIM on the native decoded video. Audio uses decoded floating point stereo PCM, sample-aligned waveform SNR and change in RMS level. The thresholds in the protocol are exploratory and uncalibrated. A failed signal comparison cannot rank perceived quality. All five C panda files match archived head_on and all five A panda files match head_off by direct cmp. Repeated identical MP4s reuse the same 80 KiB parts.

## Reproduce

Start at the evidence repository root with Git, Bash, sha256sum, Python, NumPy and FFmpeg (tested with FFmpeg 9.0.2). Run python3 reassemble.py, python3 5263ead2d/verify.py, then python3 5263ead2d/quality.py. Use ffmpeg with AAC and H.264 support. The verifier recomputes performance, hash checks and sampled memory. The signal script decodes all nine outputs. Codec versions may differ at the last decimal.

For serving, install the measured commit in the Ascend environment, set MODEL_PATH, cd 5263ead2d, then run bash serve.sh B. In a second shell from that directory, run bash request.sh 11 /dev/null panda and bash request.sh 100 run.mp4 panda. Use the block order and repetitions in protocol.md, replacing panda with city or sea for the extra samples. Restart between blocks. Local stack: CANN 9.3.0, torch 2.10.0, torch_npu 2.10.0.post4, Python 3.11.6. All runs included the same private 13-file vLLM 0.32 [compatibility patch fingerprints](../compatibility.sha256). Exact reproduction requires equivalent integration.

## Failure regression

[94 tests](tests.log) passed with 15 warnings in 197.65 s. [Ruff](ruff.log) passed on all three changed Python files. From the source root with a free NPU visible:

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m pytest -v tests/diffusion/models/magi2/test_{npu_layers,mhc_fast_path_guards,npu_attention,native_packing,pipeline_magi2,native_dlo_allgather}.py --tb=short
```

For the separate fault test run [inject.py](inject.py) from the root of a disposable copy of the same source, put that checkout on PYTHONPATH, start C and send one 11-step request. This intentionally kills that replica. [Filtered events](packing-failure.txt) show rank 2 raising a simulated OOM in process_input, with no recovery vote. The executor observed exit 70 and three peer exits with code 124. HTTP 500 arrived about 63 seconds after injection. This is consistent with watchdog expiry, not immediate graceful peer shutdown. No native stall was injected. Restart before serving again. The performance tests used uninstrumented code.
