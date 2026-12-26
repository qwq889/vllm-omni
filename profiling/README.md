# MAGI-2 Preview device profiling

These are separate instrumented runs on Ascend 950DT cards **1, 2, 3, 4**. The request-latency runs used cards **3, 5, 6, 7**. Use the timings below to inspect where work changed, and the uninstrumented requests for end-to-end comparisons.

Each group started a fresh four-rank service, warmed up for 11 steps, and generated one 100-step video. The external hook captured Transformer forwards 41–50 on all ranks. This gives 40 rank-steps per group, with 40 Attention calls and 80 BF16-input/BF16-output RMSNorm calls per rank-step. The four 100-step MP4s have the same SHA256 as the timing baseline.

| Group | Step (ms) | Eligible RMSNorm kernel sum (ms) | Eligible RMSNorm elapsed (ms) | Casts in eligible calls | Attention elapsed (ms) | Communication ∩ FA (ms) | Communication covered | Second QKV chunk covered by first FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Both off | 1473.05 | 12.533 | 14.975 | 160 | 195.19 | 0 | 0% | — |
| B · BF16 RMSNorm | 1465.43 | 3.344 | 5.761 | 0 | 196.13 | 0 | 0% | — |
| C · Ulysses overlap | 1463.37 | 12.534 | 14.981 | 160 | 183.70 | 11.727 | 25.39% | 79.19% |
| D · Both on | 1458.16 | 3.345 | 5.768 | 0 | 183.84 | 11.722 | 25.32% | 79.16% |

All table values except percentages are means of per-rank, per-step totals. Each group has one profiled request. Ranks and steps within a request are correlated. Differences between rows do not estimate statistical significance. Do not add individual scope savings to infer request speedup.

## Verify the measurements

Run `python verify.py` from this directory with standard Python 3.11 and no accelerators. The script verifies the archive hash, options, steps, per-call counts, and timeline intersections. It rebuilds [summary.csv](summary.csv) and [rank_summary.csv](rank_summary.csv) in memory and compares every field. The largest difference between a Transformer MSTX range and its separate NPU event pair was 0.155 ms or less.

For manual inspection, run `tar -xJf traces.tar.xz`. Each group contains four rank folders. The archive includes the following files.

- `options.json` contains resolved flags for each rank. `steps.jsonl` records measured steps, configuration outcomes and total forward count. Absolute clock values were removed. Each C and D rank selected the CCU group 400 times, validated one layout, and reported zero rejected layouts.
- `steps.csv` contains Transformer MSTX ranges. `ops.csv` gives counts and kernel sums by operator. `events.csv` records elapsed NPU event times in microseconds. The hook logs were normalized to one record per line.
- `scopes.csv` records each marked scope. `RMSbf` identifies eligible calls by input and output dtype, even when the switch is off. `work` sums kernels starting inside the scope. `span` measures elapsed time. `casts` and `cast` count and time Cast kernels there. Other Casts remain in the model.
- `layers.csv` records each Attention scope in execution order. `timeline.csv` gives its relative AllToAllV and FlashAttention (FA) intervals in microseconds. Other elapsed-time fields use milliseconds. The last communication is the output exchange. A and B have one QKV exchange and one FA kernel before it. C and D have two of each.
- `overlap_pct` divides the sum of communication and FA interval intersections by the summed communication interval union lengths. `q2_hidden_pct` divides the intersection of the second QKV exchange and first FA by second-exchange time. Unions are computed within each Attention call before aggregation. HCCL intervals can include waiting. Covered time is not equivalent to end-to-end savings.

## Reproduce the capture

1. Use the same four-rank model, flags, seed and request as in the timing study. Start a new server for each group. Set `RUN_LOG` to an empty absolute directory and prepend the absolute path of [collector](collector/) to `PYTHONPATH` for this process and its workers. The original [hook](collector/sitecustomize.py) uses torch_npu Level1, NPU activities, MSTX, and deferred analysis.
2. Send one 11-step warm-up. Create an empty file named `collect` in `RUN_LOG` before the single 100-step request. Save the response and stop the server after the request.
3. In a configured CANN environment, run `msprof --export=on --type=db --output="$PROF_DIR"` once for each generated `PROF_*` directory, using its absolute path. Then run `python parse_msprof.py "$RUN_LOG"` on the fresh capture. [The parser](parse_msprof.py) reads the four databases and writes steps, scopes, operators, layers and timelines. Use a separate working directory to keep the published samples intact.

[Database hashes](database_hashes.csv) identify the 16 original msprof SQLite files by group and rank. Those full databases are retained separately. This package contains the exported measurement tables, configuration records and event evidence used to recompute the results. Hashes alone cannot reconstruct the databases.

