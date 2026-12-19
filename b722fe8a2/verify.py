from pathlib import Path
import hashlib, json, math, statistics, subprocess
import numpy as np

root = Path(__file__).resolve().parent.parent
data = root / 'b722fe8a2'
summary = json.loads((data / 'summary.json').read_text())
log = (data / 'client.log').read_text().splitlines()

def decode(p):
    buf = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(p), '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    return np.frombuffer(buf, dtype=np.uint8).reshape(125, 256, 448, 3)

frames = {}
for mode in ('on', 'off'):
    path = data / mode / 'run_1.mp4'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    times = []
    for i, line in enumerate(log):
        if line.startswith('measure ' + mode + ' '):
            code, seconds = log[i + 1].split()
            assert code == '200' and log[i + 2].split()[0] == digest
            times.append(float(seconds))
    record = summary[mode]
    assert record['sha256'] == [digest] * 5 and times == record['seconds']
    for key in ('mean', 'median', 'stdev'):
        assert math.isclose(getattr(statistics, key)(times), record[key])
    print(mode, digest, statistics.mean(times))
    frames[mode] = decode(path)

for name, ref in [('off', frames['off']), ('historical on', decode(root / '4db86cc95/all-eight/run_1.mp4')), ('guarded on', decode(root / '590f0193b/on/run_1.mp4'))]:
    delta = frames['on'].astype(np.float32) - ref
    mse = np.square(delta).mean(dtype=np.float64)
    print('on vs', name, 'different frames', np.any(delta, axis=(1, 2, 3)).sum(),
          'RGB PSNR', 10 * math.log10(255**2 / mse) if mse else math.inf)

import re

for mode in ("on", "off"):
    record = summary[mode]
    text = (data / mode / "server-extract.log").read_text()
    engine = [float(t) for t in re.findall(r"engine=([0-9.]+)s", text)]
    assert len(engine) == 6 and engine[1:] == record["engine_s"]
    flags = json.loads((data / mode / "worker-flags.json").read_text())
    assert len(flags) == 4
    for values in flags.values():
        assert len(values) == 8
        for key, value in values.items():
            assert value == ("0" if mode == "off" else "2" if key.endswith("_CHUNKS") else "1")
    gap = [a - b for a, b in zip(record["seconds"], engine[1:])]
    for name, values in (("HTTP", record["seconds"]), ("engine", engine[1:]), ("HTTP minus engine", gap)):
        result = statistics.mean(values), statistics.median(values), max(values), statistics.stdev(values)
        print(mode, name, "mean / p50 / p100 / sample sd", " / ".join(f"{v:.2f}" for v in result))

trace = (data / "hccl-sinkhorn.txt").read_text()
assert sorted(re.findall(r"FAILTEST rank=([0-9]) entering", trace)) == list("013")
assert "rank=2 raising" in trace and "exitcode=70" in trace and "500 Internal Server Error" in trace
assert sorted(re.findall(r"Worker ([0-9]): Shutdown signal received", trace)) == list("0123")
assert json.loads((data / "fault-flags.json").read_text()) == json.loads((data / "on/worker-flags.json").read_text())
assert "89 passed" in (data / "tests.log").read_text()
print("Four-rank failure trace and worker settings verified")

import csv
from datetime import datetime

def timestamp(value):
    return datetime.fromisoformat(value).timestamp()

with (data / "hbm.csv").open() as stream:
    samples = [(timestamp(r["timestamp"]), int(r["card"]), int(r["used_MiB"])) for r in csv.DictReader(stream)]
for mode in ("on", "off"):
    record = summary[mode]
    peaks = []
    for index, line in enumerate(log):
        if not line.startswith("measure " + mode + " "):
            continue
        start = timestamp(line.split()[-1])
        end = start + float(log[index + 1].split()[1])
        peaks.append([max(m for t, c, m in samples if c == card and start <= t <= end) for card in summary["cards"]])
    assert peaks == record["per_run_MiB"] and list(map(max, zip(*peaks))) == record["peak_MiB"]
    print(mode, "sampled peak MiB", record["peak_MiB"])
pct = 100 * (1 - summary["on"]["mean"] / summary["off"]["mean"])
assert math.isclose(pct, summary["mean_latency_reduction_pct"])
print(f"Mean HTTP latency reduction {pct:.2f}%")
