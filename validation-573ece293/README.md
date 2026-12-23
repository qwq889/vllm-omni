# MAGI-2 · startup safety and Ascend kernel regression tests

[Source 573ece293](https://github.com/qwq889/vllm-omni/commit/573ece2932d7ecb35809d93aabdbf3f536552ceb) · [Source hashes](source.json) · [Resident performance scope](../performance-scope/README.md)

## Single-device PRE and POST

One Ascend 950DT, CANN 9.3.0, vLLM 0.35.0, Python 3.11.6. The [unmodified pytest run](test.log) passed both tests in 17.59 s. The [instrumented repeat](metrics.log) kept the original assertions and [logged differences](report.py) on CPU in FP64 after each check. The tests assert a vendor call and a fused result. The comparison reference is eager/native. FP64 here describes error reporting only. The tests use fixed, bounded synthetic inputs (32 tokens, four streams, hidden size 3072).

| Output | Shape | Max absolute error | MAE | Violations |
|---|---|---:|---:|---:|
| PRE branch BF16 | 32 × 3072 | 0.015625 | 0.000954777 | 0 |
| PRE post coefficients FP32 | 32 × 4 | 2.38419e-7 | 5.68107e-8 | 0 |
| PRE gated residual FP32 | 32 × 4 × 4 | 4.47035e-7 | 1.12974e-7 | 0 |
| POST BF16 | 32 × 4 × 3072 | 0.015625 | 0.001552601 | 0 |

Each element uses absolute tolerance plus relative tolerance times absolute reference. BF16 uses 0.01 and 0.016, FP32 uses 0.0001 and 0.002. See [full precision values](outputs.json). Non-fatal warnings include the SciPy/NumPy version mismatch and missing generated package version. These operator regressions do not replace the [real-model measurements](../scenes-38334762b/README.md).

## AllGather DLO and fused Sinkhorn

DLO replicas share weight collectives. A global error vote would reject unrelated requests, while an isolated early return could leave other replicas waiting for weights. All ranks now agree on configuration and reject this combination before model construction. The sampler uses its own parallel group. Resident inference keeps its existing vote once per forward.

- [46 Windows CPU/Gloo tests](dec23-combined.log) passed in an [isolated harness](dec23_check.py) with dependency stubs and extracted production initializer/configuration code. Coverage includes simulated DP4 and DP2/SP2 startup rejection, precedence, invalid options, POST argument order and transpose, ineligible input, OOM and failure caching.
- [Four local Gloo processes](dec23-gloo.log) checked both DP settings via the [startup harness](dec23_gloo.py). All ranks rejected DLO plus Sinkhorn and rank disagreement, then accepted DLO with fusion off and resident with fusion on. This exercises WORLD configuration agreement without creating real SP subgroups or running DLO generation.
- [Windows pre-commit](dec23-pc.log) across the 15 PR files passed 21 hooks with 8 no-match skips.
- No new HCCL fault injection, performance run or full-model quality measurement. Paths in logs have been shortened.

## Verification

From the evidence root run `python3 validation-573ece293/verify.py ../magi2-source` with the pinned source commit available. Omit the argument for log-only checks. From that source checkout, with E set to the absolute path to this evidence folder, use the following commands in the corresponding environments.

```bash
# CPU with pytest and PyTorch (Windows harness)
python "$E/dec23_check.py" -v
python "$E/dec23_gloo.py"
# Ascend with a single allocated device visible and the project environment active
T=tests/diffusion/models/magi2/test_npu_layers.py
python -m pytest -vv -s "$T::test_real_npu_mhc_pre_matches_eager" "$T::test_real_npu_mhc_post_matches_native"
PYTHONPATH="$PWD:$PYTHONPATH" python "$E/report.py" -q -s "$T::test_real_npu_mhc_pre_matches_eager" "$T::test_real_npu_mhc_post_matches_native"
```
