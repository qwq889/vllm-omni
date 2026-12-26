# MAGI-2 Preview | Same-card timing

The timed run used [68cca87ad](https://github.com/qwq889/vllm-omni/commit/68cca87ad4db7ade6ab9d992041ae8bb5bc457cc) on four Ascend 950DT devices (physical IDs 3, 5, 6 and 7) on 2026-12-25. This revision and the PR merge [3fc5f5925](https://github.com/qwq889/vllm-omni/commit/3fc5f5925aed66203f69817b2bd364546b20b9d9) have the same Git tree, `59d4ba4a9b4d2a9aae295e88969eadebb95fa9ac`. No profiler was active during timing.

| Group | RMSNorm BF16 | Ulysses overlap | n | HTTP mean / median (s) | HTTP mean reduction | Engine mean (s) | Peak (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| A | Off | Off | 5 | 170.97 / 170.51 | Baseline | 170.45 | 81,842 |
| B | On | Off | 10 | 167.53 / 166.63 | 2.01% | 167.00 | 81,786 |
| C | Off | On | 5 | 169.88 / 169.14 | 0.64% | 169.01 | 82,754 |
| D | On | On | 5 | 167.41 / 167.78 | 2.08% | 166.63 | 82,690 |

## Sampling and interpretation

The five service launches ran sequentially in the order B2, B3, A, C, D. Each launch had one 100-step warm-up and five serial 100-step measured requests. B pools its ten individual measurements from rounds 2 and 3. Round 1 and the original A/C/D measurements used devices 1-4 and are outside this same-card comparison. Profiling used that other device set and is reported separately. The service checked ownership before each request and a separate monitor watched for unrelated processes on the selected devices.

The reductions compare each statistic with A as `100 * (1 - candidate / A)`. Treat them as descriptive. Runs were grouped by configuration and unevenly replicated. In particular, D's mean is only 0.12 s below B's, smaller than their within-group sample standard deviations, and B has the lower median. The results do not establish a reliable additional speedup of D over B.

## How to reproduce

Use the MAGI-2 Preview NPU recipe at the tested revision. Use one process per card, eager execution, tensor parallel degree 1 and Ulysses degree 4. Run with CANN 9.3.0 and vLLM 0.35.0. For each batch, apply the exact four environment values in [flags.csv](flags.csv), keep the other settings fixed and restart the service. Use the device selection appropriate for your host.

```bash
export ASCEND_RT_VISIBLE_DEVICES=3,5,6,7
export HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# Apply the environment values from flags.csv for this batch before serving.
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --enforce-eager --stage-init-timeout 3600 --init-timeout 3600 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}'
```

Submit the fields from [request.json](request.json) as multipart form data to `POST /v1/videos/sync`, with `extra_params` serialized as JSON and the Accept header set to `video/mp4`. Keep the fixed prompt, seed 42, 448 x 256 resolution, 125 frames and 12.5 fps. A single prompt and seed test reproducibility for this input only.

## Audit the results

- [samples.csv](samples.csv) contains 30 sanitized request records in execution order. Curl reports HTTP status and total request time. Engine time comes from the corresponding service `OmniTiming` record in serial request order. The host measurement window includes the request wrapper. Each record also contains the MP4 byte count and SHA-256.
- [memory.csv.gz](memory.csv.gz) retains 2,291 in-window samples of worker memory from `npu-smi info`, indexed by batch, run and seconds from request start. The peak is the largest observed per-worker value on any one card, in MiB. Sampling can miss short-lived peaks. No device-wide totals, process IDs or absolute timestamps are required.
- [summary.csv](summary.csv) excludes the five warm-ups. It contains means, medians, sample standard deviations and peak memory. A direct byte comparison against A/1 also passed for every archived source output, including warm-ups. See the [video manifest](../videos/manifest.csv) for the archived file paths.

Run these checks from this directory with Python 3.10+ and the standard library. The optional last command verifies the original MP4 against the recorded digest. The root verifier also checks each archived MP4.

```bash
python verify.py
python verify.py --print-summary
python verify.py --mp4 ../videos/timing/A/1.mp4
```
