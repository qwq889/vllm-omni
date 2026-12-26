"""Check archived profiler slices and regenerate both aggregate tables in memory."""
import csv
import hashlib
import io
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "7be4b2e310245558c476357cc25d0e3f998b26e918ae55fb4b5c87a4430b63dd"
STEPS = set(range(41, 51))


def duration(intervals):
    """Union length of a set of relative microsecond intervals, in ms."""
    end = 0
    total = 0.0
    for a, b in sorted(intervals):
        assert 0 <= a < b
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total / 1000


def overlap(a, b):
    return duration(a) + duration(b) - duration(a + b)


def rank_records(files, group, rank):
    prefix = f"{group}/rank{rank}/"
    bf16 = group in "BD"
    ovl = group in "CD"
    settings = json.loads(files[prefix + "options.json"])
    assert settings["flags"] == dict(rms_norm_bf16=bf16, ulysses_overlap=ovl)
    marks = [json.loads(line) for line in files[prefix + "steps.jsonl"].splitlines()]
    assert all(item["rank"] == rank for item in marks)
    assert [item["step"] for item in marks if item.get("profile")] == sorted(STEPS)
    assert marks[-1]["total_steps"] == 100
    done, = [item for item in marks if item.get("done")]
    assert done["validated"] == int(ovl) and not done["bad"]
    assert done["counts"] == ({"CCU_hit": 400} if ovl else {})

    def read(name):
        data = list(csv.DictReader(io.StringIO(files[prefix + name + ".csv"])))
        assert {int(row["step"]) for row in data} == STEPS
        if name != "events":
            assert all(row["group"] == "profile/" + group and int(row["rank"]) == rank for row in data)
        return data

    steps = read("steps")
    layers = read("layers")
    ops = read("ops")
    scopes = read("scopes")
    events = read("events")
    intervals = defaultdict(list)
    for row in read("timeline"):
        intervals[int(row["step"]), int(row["layer"])].append(row)
    assert len(steps) == 10 and len(layers) == len(intervals) == 400
    for layer in layers:
        key = int(layer["step"]), int(layer["layer"])
        marks = intervals.pop(key)
        comm, fa = [], []
        for item in marks:
            start = float(item["start_us"])
            end = float(item["end_us"])
            assert 0 <= start < end <= float(layer["span"]) * 1000 + 1e-6
            if item["op"].startswith("hcom_alltoall"):
                comm.append((start, end))
            else:
                assert "AttentionScore" in item["op"]
                fa.append((start, end))
        comm.sort()
        fa.sort()
        assert len(comm) == int(layer["commN"]) == 2 + ovl
        assert len(fa) == int(layer["faN"]) == 1 + ovl
        derived = dict(comm=duration(comm), fa=duration(fa), qkv=duration(comm[:-1]),
                       post=duration(comm[-1:]), overlap=overlap(comm, fa),
                       exposed=duration(comm) - overlap(comm, fa), q2=duration(comm[1:-1]),
                       q2fa1=overlap(comm[1:-1], fa[:1]))
        for name, value in derived.items():
            assert math.isclose(float(layer[name]), value, abs_tol=1e-8), (key, name)
    assert not intervals
    for row in steps:
        step = row["step"]
        step_ops = [op for op in ops if op["step"] == step]
        assert sum(int(op["n"]) for op in step_ops) == int(row["kernels"])
        assert sum(int(op["n"]) for op in step_ops if op["op"] == "Cast") == int(row["castN"])
        step_layers = [layer for layer in layers if layer["step"] == step]
        assert sorted(int(layer["layer"]) for layer in step_layers) == list(range(1, 41))
        eligible = [s for s in scopes if s["scope"] == "RMSbf" and s["step"] == step]
        assert len(eligible) == 80
        assert all(int(s["casts"]) == (0 if bf16 else 2) for s in eligible)
        attention = [s for s in scopes if s["step"] == step and s["scope"] in ("OVL", "plain")]
        assert len(attention) == 40
        for scoped, layer in zip(attention, step_layers):
            assert scoped["scope"] == ("OVL" if ovl else "plain") and scoped["span"] == layer["span"]
        event, = [e for e in events if e["scope"] == "Step" + step]
        row["event_ms"] = float(event["us"]) / 1000
    return steps, layers, scopes, done


def aggregate(group, label, records):
    steps = [row for rec in records for row in rec[0]]
    layers = [row for rec in records for row in rec[1]]
    rms = [row for rec in records for row in rec[2] if row["scope"] == "RMSbf"]

    def avg(rows, key):
        return math.fsum(float(row[key]) for row in rows) / len(steps)

    q2 = avg(layers, "q2")
    comm = avg(layers, "comm")
    row = dict(group=group, rank=label, rank_steps=len(steps), attention_calls_total=len(layers),
               ccu_group_hits_total=sum(rec[3]["counts"].get("CCU_hit", 0) for rec in records),
               step_ms=avg(steps, "wall"), max_event_delta_ms=max(abs(float(t["wall"]) - t["event_ms"]) for t in steps),
               rms_calls=len(rms) / len(steps), rms_casts=avg(rms, "casts"), rms_cast_ms=avg(rms, "cast"),
               rms_work_ms=avg(rms, "work"), rms_span_ms=avg(rms, "span"), all_casts=avg(steps, "castN"),
               attention_ms=avg(layers, "span"), comm_ms=comm, fa_ms=avg(layers, "fa"),
               overlap_ms=avg(layers, "overlap"), exposed_ms=avg(layers, "exposed"),
               overlap_pct=100 * avg(layers, "overlap") / comm, q2_ms=q2, q2fa1_ms=avg(layers, "q2fa1"),
               q2_hidden_pct=100 * avg(layers, "q2fa1") / q2 if q2 else "")
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def tables():
    archive = HERE / "traces.tar.xz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256
    with tarfile.open(archive, "r:xz") as fh:
        files = {m.name: fh.extractfile(m).read().decode("utf8") for m in fh if m.isfile()}
    assert len(files) == 16 * 8
    by_rank = []
    summary = []
    for group in "ABCD":
        records = [rank_records(files, group, rank) for rank in range(4)]
        by_rank.extend(aggregate(group, i, [record]) for i, record in enumerate(records))
        summary.append(aggregate(group, "all", records))
    for name, rows in [("summary.csv", summary), ("rank_summary.csv", by_rank)]:
        text = io.StringIO()
        writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield name, text.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    for name, text in tables():
        assert text == (HERE / name).read_text(encoding="utf8"), name
        print(name, "verified")
    print("16 rank traces, 160 rank-steps, 6,400 attention calls and 12,800 eligible RMSNorm calls verified.")

