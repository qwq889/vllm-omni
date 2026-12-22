# Applicability of the resident benchmark

[Measured source](https://github.com/qwq889/vllm-omni/commit/e1c5075cbbf32192826a143fb716166df988c593) · [Compared source](https://github.com/qwq889/vllm-omni/commit/67049d47c7dce5f21305cd2e124219157497eea5) · [Complete diff](changes.diff) · [Machine-readable result](result.json) · [Measurements](../README.md#four-npu-results--e1c5075cb)

The mean HTTP reduction of 6.96%, engine reduction of 7.07% and peak sampled memory increase of 828 MiB/device were measured at e1c5075cb on four Ascend 950DTs, resident BF16 eager TP1/SP4. A0 and G each ran five fixed panda requests after a 100-step warmup. No performance rerun was performed at 67049d47c.

## What changed

| Commit | Effect on the measured configuration |
|---|---|
| 5b683d2a9 | Removed comments from guards and tests. |
| 38334762b | Added startup rejection of AllGather DLO with PRE, tests and recipe guidance. |
| 67049d47c | Updated recipe quality warnings only. |

The complete Git comparison contains four files. Two are a test and a recipe. Of the two production files, the entire mhc.py AST is unchanged (13 functions). In pipeline_magi2.py, only two of 39 module functions and direct methods changed. Replacing those two definitions with the old ones yields an identical module AST, including imports, constants and class bodies.

Inspection of the two changed definitions in [the patch](changes.diff) explains why this matters. Magi2Pipeline.__init__ passes the existing mmap_dlo value to _npu_options before model construction. With resident weights this is false. The new branch cannot assign the PRE rejection sentinel -2. Parsed PRE values are -1, 0 or 1, and valid off/on settings remain 0/1. The startup all-gather uses the same flags and the additional rejection check never fires. The benchmark excludes initialization. The five fast paths, forward vote, attention collectives and sampled denoising loop have unchanged source.

These historical measurements therefore inform the same warmed resident workload at the compared revision. Static inspection cannot guarantee identical timings, memory peaks or environment behavior. This comparison excludes startup costs, DLO, other workloads and future revisions. It does not isolate individual feature gains from the all-on run.

## Reproduce from the evidence root

Use Python 3.10+ and a Git repository containing both source commits. The script reads committed blobs without importing the project or loading a model. It compares the full patch, exact file inventory, AST results and JSON report. It requires no accelerator.

```bash
git clone --single-branch --branch feat/magi2-features-minimal https://github.com/qwq889/vllm-omni.git ../magi2-source
python3 performance-scope/verify.py ../magi2-source
```

The patch uses Git's Myers algorithm, three lines of context and full object IDs (generated with Git 2.52.0). If patch formatting differs across Git versions, inspect the source comparison and use the recorded Git version before drawing conclusions.
