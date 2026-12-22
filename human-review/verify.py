"""Recompute paired 1-5 means and preference counts. Python 3.10+, standard library."""
from collections import Counter
from pathlib import Path
from statistics import mean
import hashlib
import json

root = Path(__file__).resolve().parent
dims = ["Prompt and action", "Visual structure", "Motion stability", "Audio naturalness",
        "Sound-event match", "A/V sync", "Overall"]
scenes = ["panda", "city", "sea"]


def read(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


def check(ok):
    if not ok:
        raise ValueError("Evidence mismatch")


clips = read("clips")
for clip in clips.values():
    mp4 = root.parent / "originals" / clip["group"] / (clip["scene"] + ".mp4")
    check(hashlib.sha256(mp4.read_bytes()).hexdigest() == clip["sha256"])

original = read("88-original")
item = original["items"][1]
check(item["scene"] == "sea" and clips[item["ids"][1]]["group"] == "G" and item["r3"] == "4")
item["r3"] = "5"
check(original == read("88"))


def pairs(before=False):
    rows = []
    for rid in ["23", "56", "88"]:
        record = read("88-original" if before and rid == "88" else rid)
        check(record["id"] == rid and record["protocol"] == "quick-ag-v1")
        check(sorted(x["scene"] for x in record["items"]) == sorted(scenes))
        for x in record["items"]:
            check(x["heardl"] and x["heardr"] and x["kind"] == "main")
            check(x["fl"] == x["fr"] == x["comment"] == "无")
            sides = [clips[k] for k in x["ids"]]
            check(all(c["scene"] == x["scene"] for c in sides))
            left, right = [c["group"] for c in sides]
            check({left, right} == {"A", "G"})
            row = {"id": rid, "scene": x["scene"], "left": left,
                   "preference": {"左": left, "右": right, "相当": "tie"}[x["pref"]]}
            for side, group in zip("lr", [left, right]):
                scores = [int(x[side + str(i)]) for i in range(6)]
                check(all(1 <= v <= 5 for v in scores))
                row[group] = scores
            rows.append(row)
    return rows


def summary(rows):
    report = {}
    for scene in scenes + ["all"]:
        subset = [r for r in rows if scene == "all" or r["scene"] == scene]
        counts = Counter(r["preference"] for r in subset)
        data = {"G/tie/A": [counts[k] for k in ["G", "tie", "A"]]}
        for i, name in enumerate(dims):
            a, g = [mean(r[k][i] if i < 6 else mean(r[k]) for r in subset) for k in ["A", "G"]]
            data[name] = {k: round(v, 3) for k, v in zip(["A", "G", "delta"], [a, g, g - a])}
        report[scene] = data
    return report


result = {"pairs": pairs(), "corrected": summary(pairs()), "as_exported": summary(pairs(True))}
check(result == read("results"))
print(json.dumps(result["corrected"]["all"], indent=2))
