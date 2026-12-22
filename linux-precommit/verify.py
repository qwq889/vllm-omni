"""Check the Linux pre-commit evidence with the Python standard library."""
from pathlib import Path
from collections import Counter
import hashlib, json, re

root = Path(__file__).resolve().parent
def read(name):
    return (root / name).read_text(encoding="utf-8")

meta = json.loads(read("runs.json"))
pr = set(read("pr-files.txt").splitlines())
assert len(pr) == 15
results = {}
for label in ("head", "base", "focus"):
    run = meta[label]
    log = read(label + ".log")
    assert log.splitlines()[1] == run["sha"]
    assert log.rstrip().endswith("rc=" + str(run["exit"]))
    statuses = re.findall(r"^(.+?)\.{4,}(?:\(no files to check\))?(Passed|Failed|Skipped)$", log, re.M)
    counts = Counter(status for _, status in statuses)
    assert counts == Counter(run["hooks"]), (label, counts)
    failed = {name for name, status in statuses if status == "Failed"}
    paths = set(read(label + "-changed.txt").splitlines())
    assert len(paths) == run["changed"] and not paths & pr
    md = Counter(line for line in log.splitlines() if re.search(r" error MD\d+", line))
    mypy = Counter(line for line in log.splitlines() if ": error: " in line)
    assert sum(md.values()) == (0 if label == "focus" else 211)
    assert sum(mypy.values()) == (0 if label == "focus" else 964)
    hits = [line for line in log.splitlines() if not line.startswith("Finding:") and any(p in line for p in pr)]
    assert not hits, hits[:2]
    print(label, dict(counts), len(paths), "modified paths")
    results[label] = (failed, paths, md, mypy)
assert results["head"] == results["base"]
assert meta["head"]["diff_sha256"] == meta["base"]["diff_sha256"]
assert meta["focus"]["diff_sha256"] == hashlib.sha256(b"").hexdigest()
print("Matching failures:", sorted(results["head"][0]))
print("Matched diagnostic multisets and path lists. Recorded diff hashes agree.")

