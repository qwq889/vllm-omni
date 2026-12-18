from pathlib import Path
import hashlib, json, math, statistics, subprocess
import numpy as np

root = Path(__file__).resolve().parent.parent
data = root / '7bf5f3820'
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
