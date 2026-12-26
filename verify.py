"""Verify the recorded two-option experiment with standard Python 3.11."""
import csv
import hashlib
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
