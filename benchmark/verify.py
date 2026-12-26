"""Verify sanitized same-card measurements. Python 3.10+, standard library."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BATCHES = ("B2", "B3", "A", "C", "D")
CARDS = ("card3_MiB", "card5_MiB", "card6_MiB", "card7_MiB")
RUNS = ("warmup", "1", "2", "3", "4", "5")


def verify(mp4):
    with (ROOT / "flags.csv").open() as f:
        flags = list(csv.DictReader(f))
    assert tuple(row["batch"] for row in flags) == BATCHES
    for row in flags:
        g = row["batch"][0]
        assert row["MAGI2_NPU_RMS_NORM_BF16"] == str(int(g in "BD"))
        assert row["MAGI2_ULYSSES_OVERLAP"] == str(int(g in "CD"))
        assert row["MAGI2_MHC_FUSION"] == row["MAGI2_NORM_ROPE"] == "0"
    request = json.loads((ROOT / "request.json").read_text())
    assert request["num_inference_steps"] == 100 and request["seed"] == 42
    memory = defaultdict(list)
    with gzip.open(ROOT / "memory.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            memory[row["batch"], row["run"]].append(row)
    with (ROOT / "samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = [(b, r) for b in BATCHES for r in RUNS]
    assert [(s["batch"], s["run"]) for s in rows] == keys
    assert set(memory) == set(keys)
    ref = next(s for s in rows if (s["batch"], s["run"]) == ("A", "1"))
    if mp4:
        assert hashlib.sha256(mp4.read_bytes()).hexdigest() == ref["sha256"]
    groups = defaultdict(list)
    for s in rows:
        assert s["group"] == s["batch"][0] and s["http_status"] == "200"
        assert 0 < float(s["engine_s"]) <= float(s["http_s"]) <= float(s["window_s"])
        assert s["sha256"] == ref["sha256"] and s["mp4_bytes"] == ref["mp4_bytes"]
        mem = memory[s["batch"], s["run"]]
        assert len(mem) == int(s["memory_samples"]) > 0
        times = [float(m["offset_s"]) for m in mem]
        assert times == sorted(times) and 0 <= times[0] <= times[-1] <= float(s["window_s"])
        for key in CARDS:
            assert max(int(m[key]) for m in mem) == int(s[key])
        assert int(s["peak_MiB"]) == max(int(s[key]) for key in CARDS)
        if s["run"] != "warmup":
            groups[s["group"]].append(s)

    result = []
    baseline = {}
    for g in "ABCD":
        subset = groups[g]
        assert len(subset) == (10 if g == "B" else 5)
        row = dict(group=g, n=len(subset), peak_MiB=max(int(s["peak_MiB"]) for s in subset))
        for metric in ("http", "engine"):
            vals = [float(s[metric + "_s"]) for s in subset]
            for fn in (statistics.mean, statistics.median, statistics.stdev):
                key = metric + "_" + fn.__name__
                v = fn(vals)
                row[key + "_s"] = f"{v:.6f}"
                if fn != statistics.stdev:
                    base = baseline.setdefault(key, v)
                    row[key + "_reduction_pct"] = f"{100 * (1 - v / base):.5f}"
        result.append(row)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return buf.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so checks are enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mp4", type=Path, help="Original output file to compare with A/1")
    parser.add_argument("--print-summary", action="store_true")
    args = parser.parse_args()
    summary = verify(args.mp4)
    if args.print_summary:
        print(summary, end="")
    else:
        assert summary == (ROOT / "summary.csv").read_text()
        print("Verified 25 measurements, 5 excluded warm-ups, all sampled peaks and output hashes.")
