"""Verify the recorded two-option experiment with standard Python 3.11."""
import csv
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O")
root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, path = line.split("  ", 1)
    file = (root / path).resolve()
    assert file.is_relative_to(root) and hashlib.sha256(file.read_bytes()).hexdigest() == digest, path
for folder in ("benchmark", "profiling"):
    subprocess.run([sys.executable, "-B", "verify.py"], cwd=root / folder, check=True)
ref = (root / "videos/timing/A/1.mp4").read_bytes()
with (root / "videos/manifest.csv").open() as f:
    rows = list(csv.DictReader(f))
files = {row["path"] for row in rows}
with (root / "benchmark/samples.csv").open() as f:
    expected = {"videos/timing/{batch}/{run}.mp4".format(**r) for r in csv.DictReader(f)}
expected.update(f"videos/profiling/{g}/1.mp4" for g in "ABCD")
assert len(rows) == 34 and files == expected
for row in rows:
    data = (root / row["path"]).read_bytes()
    assert len(data) == int(row["bytes"]) and data == ref
    assert hashlib.sha256(data).hexdigest() == row["sha256"]
suite = ET.parse(root / "checks/overlap-cpu.xml").getroot()
assert len(suite.findall("testcase")) == 14 and all(suite.get(k) == "0" for k in ("errors", "failures", "skipped"))
print("Verified 25 timed MP4s, 4 profiled MP4s, 5 warm-ups, and 14 passing CPU test records.")

checks = root / "checks"
revisions = json.loads((checks / "revisions.json").read_text(encoding="utf-8"))
run = json.loads((checks / "pre-commit/run.json").read_text(encoding="utf-8"))
lines = (checks / "pre-commit/pre-commit.log").read_text(encoding="utf-8").splitlines()
assert run["pr_head"] == revisions["pr_head"] and run["source_commit"] == revisions["tested"]
assert run["tree"] == revisions["identical_tree"] and run["merge_base"] == revisions["base_of_tested_commit"]
assert run["version"] == "pre-commit 4.7.0" and run["platform"] == "win32"
assert len(run["files"]) == len(set(run["files"])) == 9
assert run["exit_code"] == 0 and run["status"] == "" and run["explicit_skip"] is False
for result, expected_count in (("Passed", 21), ("Skipped", 8), ("Failed", 0)):
    matches = [line for line in lines if line.endswith(result)]
    assert len(matches) == run[result.lower()] == expected_count
    if result == "Skipped":
        assert all("(no files to check)" in line for line in matches)
print("Verified the pre-commit record for 9 files: 21 passed, 8 had no matching files, 0 failed.")
