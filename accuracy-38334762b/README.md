# MAGI-2 Preview numerical and distributed checks

[Tested code 38334762b](https://github.com/qwq889/vllm-omni/commit/38334762bbcacbe1db8f74d2aa5ab2ea11cefe55) · [Revision and hashes](revision.json) · [Output](../originals/G/panda.mp4)

The runs used 5b683d2a9 plus the exact diff later committed as 38334762b. In a code checkout, compare `git diff 5b683d2a9 38334762b | sha256sum` with the recorded patch digest. The change rejects PRE with AllGather distributed layer-wise offload (DLO) during startup rank agreement because eviction does not own the projection cache. It adds no per-step check. Timing, memory, ablations and profiling in the parent directory remain measurements of e1c5075cb. No timing claim is based on these instrumented runs.

## Two resident runs

Four Ascend 950DTs, CANN 9.3.0, vLLM 0.35.0, TP1/SP4, eager BF16, all five options enabled, MAGI2_NORM_ROPE=0. One [panda prompt](../prompts.txt) per run, seed 42, 100 steps, 448×256, 125 frames at 12.5 fps, 10 s stereo. Devices 4/5/6/7 recorded operator comparisons. Devices 0/2/4/5 repeated the trajectory for rounding attribution. Both MP4s were byte-identical to the linked historical G output. This controls for replay, without establishing perceptual equivalence to the all-off run.

At steps 1, 10, 25, 50, 75, 90 and 100, sample both attention and MLP at zero-based layers 2, 20 and 37 on all ranks. Each output has 168 full tensors. Per rank per step, 72 of 80 PRE branches fused (four multimodal layers excluded), 80 POST and 80 Sinkhorn calls fused in the first run. The fused outputs drove denoising. The eager calculations received the same operands on the side.

## Original eager comparison

[Summary](summary.csv) · [Layer breakdown](by-layer.csv) · [Probe](scripts/accuracy/hook/sitecustomize.py)

Each element must satisfy |candidate − reference| ≤ atol + rtol × |reference|. BF16 uses 0.01 and 0.016, with tensor relative L2 ≤ 0.005. FP32 PRE uses 1e-4 and 0.002 with relative L2 ≤ 0.001. Sinkhorn uses the same FP32 element tolerances and requires nonnegative outputs with row and column sum differences ≤ 0.001 each. All sampled outputs were finite. One violating element fails a tensor.

| Output | Passing tensors | Out-of-tolerance elements | Max relative L2 |
|---|---:|---:|---:|
| PRE BF16 branch input | 118/168 | 2,152 / 3,821,045,760 | 0.002979 |
| PRE FP32 post coefficients | 168/168 | 0 / 4,975,320 | 9.51e-7 |
| PRE FP32 gated residual | 168/168 | 0 / 19,901,280 | 4.12e-7 |
| POST BF16 output | 14/168 | 536,455 / 15,284,183,040 | 0.003007 |
| Sinkhorn FP32 | 168/168 | 0 / 19,901,280 | 1.22e-7 |

Sinkhorn used 20 iterations on identical 4×4 logits. Transposed fused eps=0 vs eager eps=1e-12 gave MAE 1.508e-8, max error 4.321e-7, max row/column sum deltas 3.576e-7 and 4.768e-7. Eager eps=0 vs eager eps=1e-12 gave MAE 4.262e-10. These samples cannot exclude finite errors on extreme inputs. The per-forward vote only detects non-finite results.

## FP64 attribution on the second run

[All groups and original outliers](results.csv) · [Per-tensor counts](fp64-tolerance.csv) · [Probe](scripts/rounding/hook/sitecustomize.py) · [CPU reference](scripts/rounding/analyze.py) · [Contractions](scripts/rounding/compare.cpp)

Each tensor reproduced its original exceedance count. CPU FP64 starts from the stored operands, without recovering precision lost earlier. PRE recomputes RMSNorm, projection, sigmoid and the four-stream sum. POST fixes the matrix, streams, branch and coefficients. Compare actual NPU outputs and CPU FP32 calculations to unrounded FP64. The extra FP64 comparison leaves the original eager verdicts unchanged.

| Output | Native BF16 MAE | Fused MAE | FP32 before BF16 | FP32 after one BF16 cast | MAE reduction vs native | Native / fused violations vs FP64 |
|---|---:|---:|---:|---:|---:|---:|
| PRE input | 0.002096032 | 0.001713838 | 6.412e-8 | 0.001713838 | 18.23% | 2,108 / 0 |
| POST | 0.002030106 | 0.001564768 | 2.265e-8 | 0.001564768 | 22.92% | 536,536 / 0 |

Fusion had lower MAE on all 336 tensors and was closer to FP64 on all 538,607 original violations. Some other individual elements favored eager. Of positions where the outputs differed, two rounding simulations reproduced both results for 99.9691% of PRE and 99.9971% of POST. PRE compares rounding the native coefficient before mixing with keeping it in FP32. POST compares rounding both terms before addition with one final cast. This supports rounding placement as the main explanation on this trajectory. It does not establish the internal kernel instruction sequence. Nearest-BF16 statistics use direct ties-to-even rounding. Reversed FP64 summation verified the original outlier winners. Near ties elsewhere can change with summation order.

## Safety and regression tests

[Four-rank HCCL harness](safe.py) · [Recorded outcomes](safety-results.txt) · [41 guard tests](ut.log) · [One Gloo DLO regression](native.log) · [Focused pre-commit](pc.log)

Run `torchrun --standalone --nproc-per-node=4 safe.py` with the tested checkout importable, four reserved NPUs and Ulysses degree 4. The first four cases check DLO with PRE off (0), DLO with PRE on (2), PRE on only at rank 2 (3), and resident PRE (0). All ranks agreed. The next six use the production step context. A normal call passed, rank 2 injection of NaN, +Inf or −Inf caused all ranks to reject the step (1), and NaN on rank 2 alone with other ranks skipping fusion also triggered rejection. A final normal step passed. This tests configuration and the HCCL vote in isolated processes. Full-model DLO generation and live service fault injection were outside this run. The 15-file pre-commit run passed 21 hooks with eight no-match skips. Full-repo results are historical.

## Verify

From the evidence root run `python3 verify.py`, then `python3 accuracy-38334762b/verify.py` with Python 3.10+. The latter expands [compressed records](records) into a temporary directory, regenerates the CSVs, compares per-tensor counts and checks the recorded HCCL outcomes and the original video digest. Each gzip stream contains JSON lines pairing a relative filename with its text. In results.csv, all and outliers distinguish full tensors from the original violations. Call index = 2 × layer plus 0 for attention or 1 for MLP.

To collect new inputs, put one probe's hook directory on PYTHONPATH before the server starts, set RUN_LOG to a writable directory and, for the second probe, ROUND_DIR to private temporary storage (about 136 GiB). Run each probe in a fresh server. In the rounding scripts directory, write that storage path into the file scratch, create metrics and tolerance directories and compile compare.cpp and tol.cpp separately using `g++ -O3 -fopenmp -ffp-contract=off -fPIC -shared NAME.cpp -o NAME.so`. Run analyze.py and tol.py with CPU PyTorch, then summary.py and verify_tol.py. The published records allow aggregation checks. Recomputing from model operands requires a new capture. Weights and activations are excluded.
