"""Validate the request log, decoded artifact hashes, worker flags, paired timings and sampled HBM."""
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import re
import statistics as st

root = Path(__file__).resolve().parent
blocks = ("B1", "C1", "A", "C2", "B2")
order = {"1": ["1", "2", "3", "city"], "2": ["4", "5", "sea"], "A": ["1", "2", "3", "4", "5", "city", "sea"]}


def stamp(s):
    return dt.datetime.fromisoformat(s).timestamp()


def stats(v):
    return dict(values=v, mean=st.mean(v), p50=st.median(v), p100=max(v), sample_sd=st.stdev(v))


def measure():
    lines = (root / "client.log").read_text().splitlines()
    assert lines[-1].startswith("finished ")
    assert [l.split()[1] for l in lines if l.startswith("starting ")] == list(blocks)
    with (root / "hbm.csv").open() as stream:
        samples = [(stamp(r["timestamp"]), int(r["card"]), int(r["used_MiB"])) for r in csv.DictReader(stream)]
    records = []
    settings = {}
    for block in blocks:
        mode = block[0]
        flags = json.loads((root / (block + ".flags.json")).read_text())
        assert len(flags) == 4
        for values in flags.values():
            assert len(values) == 8
            for key, value in values.items():
                disabled = mode == "A" or (mode == "B" and key == "MAGI2_NPU_MHC_SINKHORN")
                assert value == ("0" if disabled else "2" if key.endswith("_CHUNKS") else "1")
            assert settings.setdefault(mode, values) == values
        log = (root / (block + ".log")).read_text()
        engine = [float(t) for t in re.findall(r"engine=([\d.]+)s", log)]
        ids = order[block[-1]]
        assert len(engine) == len(ids) + 1
        assert re.findall(r"params: steps=(\d+)", log) == ["11"] + ["100"] * len(ids)
        indexes = [i for i, line in enumerate(lines) if line.startswith("measure " + block + " ")]
        assert [lines[i].split()[2] for i in indexes] == ids
        for j, i in enumerate(indexes):
            _, _, run, when = lines[i].split()
            status, seconds = lines[i+1].split()
            h, filename = lines[i+2].split()
            assert status == "200" and filename == f"{block}_{run}.mp4"
            prompt = "panda" if run.isdigit() else run
            mp4 = root / mode / (prompt + ".mp4")
            assert hashlib.sha256(mp4.read_bytes()).hexdigest() == h
            start = stamp(when)
            peaks = [max(m for t,c,m in samples if c == card and start <= t <= start+float(seconds)) for card in (0,2,4,6)]
            records.append(dict(block=block, run=run, prompt=prompt, http_s=float(seconds), engine_s=engine[j+1],
                                peak_MiB=peaks, sha256=h))
    assert [k for k in settings["B"] if settings["B"][k] != settings["C"][k]] == ["MAGI2_NPU_MHC_SINKHORN"]
    result = dict(requests=records)
    for mode in "ABC":
        rows = [r for r in records if r["block"][0] == mode and r["prompt"] == "panda"]
        assert len(rows) == 5
        result[mode] = dict(http=stats([r["http_s"] for r in rows]), engine=stats([r["engine_s"] for r in rows]),
                            gap=stats([r["http_s"]-r["engine_s"] for r in rows]),
                            peak_MiB=list(map(max,zip(*(r["peak_MiB"] for r in rows)))))
        print(mode, result[mode]["http"], result[mode]["peak_MiB"])
    for block in blocks:
        result.setdefault("block_http_means", {})[block] = st.mean(r["http_s"] for r in records if r["block"] == block and r["prompt"] == "panda")
    for pair in ["AB","AC","BC"]:
        x,y = [result[m]["http"]["mean"] for m in pair]
        result[pair] = dict(saved_s=x-y, reduction_pct=100*(1-y/x))
    return result

if __name__ == "__main__":
    expected = json.loads((root / "summary.json").read_text())
    got = measure()
    for key, value in got.items():
        if key == "requests":
            assert value == expected[key]
        else:
            assert json.dumps(value, sort_keys=True) == json.dumps(expected[key], sort_keys=True) or str(value) == str(expected[key])
    assert (root/"C/panda.mp4").read_bytes() == (root.parent/"b722fe8a2/on/run_1.mp4").read_bytes()
    assert (root/"A/panda.mp4").read_bytes() == (root.parent/"b722fe8a2/off/run_1.mp4").read_bytes()
    trace = (root / "packing-failure.txt").read_text()
    assert "rank=2 raising input packing OOM" in trace and "exitcode=70" in trace
    assert "rank=2 entering Sinkhorn vote" not in trace and "500 Internal Server Error" in trace
    assert "94 passed" in (root / "tests.log").read_text()
    print("All checks passed")
