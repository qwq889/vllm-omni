# Applicability of the resident benchmark

[Measured source](https://github.com/qwq889/vllm-omni/commit/e1c5075cbbf32192826a143fb716166df988c593) · [Compared source](https://github.com/qwq889/vllm-omni/commit/573ece2932d7ecb35809d93aabdbf3f536552ceb) · [Complete diff](changes.diff) · [Machine-readable result](result.json) · [Measurements](../README.md#four-npu-results--e1c5075cb)

The mean HTTP reduction of 6.96%, engine reduction of 7.07% and peak sampled memory increase of 828 MiB/device were measured at e1c5075cb on four Ascend 950DTs, resident BF16 eager TP1/SP4. A0 and G each ran five fixed panda requests after a 100-step warmup. No performance rerun was performed at 573ece293.

## What changed

| Commit | Effect on the measured configuration |
|---|---|
| 5b683d2a9 | Removed comments from guards and tests. |
| 38334762b | Added startup rejection of AllGather DLO with PRE, tests and recipe guidance. |
| 67049d47c | Updated recipe quality warnings only. |
| 573ece293 | Reject fused Sinkhorn with AllGather DLO at startup. Pass the per-replica group to the sampler. Add CPU and A5 tests and recipe guidance. |

Five files differ. Two are tests and one is the recipe. In production, the entire mhc.py AST remains identical (13 functions). Only Magi2Pipeline.__init__ and _npu_options changed among 39 functions in pipeline_magi2.py. Replacing these definitions with the measured versions gives an identical module AST, including imports, class bodies and constants.

In the [patch](changes.diff), both new incompatibility checks require mmap_dlo. Resident execution sets it to false, so neither PRE nor Sinkhorn can acquire the rejection sentinel. The startup collective receives the original flag values. The new startup_group expression evaluates to self._parallel_group, which is also passed to the sampler. The measured revision passed that same group via the replica alias. The verifier checks the new group expressions and both startup guards in addition to the complete diff and AST inventory.

The five execution paths, denoising loop and once-per-forward vote therefore have the same source and group selection for this resident benchmark. With AllGather DLO, global voting would reject unrelated requests and a single replica leaving could strand peers in the next weight collective. The new revision rejects that combination before constructing the transformer.

These historical measurements therefore inform the same warmed resident workload at the compared revision. Static inspection cannot guarantee identical timings, memory peaks or environment behavior. This comparison excludes startup costs, DLO, other workloads and future revisions. It does not isolate individual feature gains from the all-on run.

## Reproduce from the evidence root

Use Python 3.10+ and a Git repository containing both source commits. The script reads committed blobs without importing the project or loading a model. It compares the full patch, exact file inventory, AST results and JSON report. It requires no accelerator.

```bash
git clone --single-branch --branch feat/magi2-features-minimal https://github.com/qwq889/vllm-omni.git ../magi2-source
python3 performance-scope/verify.py ../magi2-source
```

The patch uses Git's Myers algorithm, three lines of context and full object IDs (generated with Git 2.52.0). If patch formatting differs across Git versions, inspect the source comparison and use the recorded Git version before drawing conclusions.
