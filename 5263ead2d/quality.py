"""Recompute the three paired video and audio comparisons for each prompt."""
import hashlib
import itertools
import json
import math
import re
import subprocess as sp
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent


def decode(path):
    command = ["ffmpeg", "-nostats", "-nostdin", "-hide_banner", "-threads", "2", "-i", str(path)]
    info = sp.run(command + ["-an", "-vf", "showinfo", "-f", "null", "-"],
                  stderr=sp.PIPE, check=True, text=True).stderr
    info += sp.run(command + ["-vn", "-af", "ashowinfo", "-f", "null", "-"],
                   stderr=sp.PIPE, check=True, text=True).stderr
    assert "448x256" in info and "12.50 fps" in info and "44100 Hz, stereo" in info
    video_pts = re.findall(r"Parsed_showinfo_.*? n:\s*\d+ .*?pts_time:([\d.-]+)", info)
    audio_pts = re.findall(r"Parsed_ashowinfo_.*?pts_time:([\d.-]+).*?nb_samples:(\d+)", info)
    assert len(video_pts) == 125 and audio_pts, (len(video_pts),len(audio_pts),video_pts[:3],video_pts[-3:])
    start = [float(video_pts[0]), float(audio_pts[0][0])]
    end = [float(video_pts[-1]) + .08, float(audio_pts[-1][0]) + int(audio_pts[-1][1]) / 44100]
    assert max(map(abs, start)) <= .08 and all(abs(v - 10) <= .08 for v in end)
    def raw(opts):
        return sp.check_output(command + ["-v", "error"] + opts + ["-"])
    frames = np.frombuffer(raw(["-an", "-pix_fmt", "rgb24", "-f", "rawvideo"]), np.uint8).reshape(125, 256, 448, 3)
    audio = np.frombuffer(raw(["-vn", "-f", "f32le"]), "<f4").reshape(-1, 2).astype(np.float64)
    assert len(audio) == 441000 and np.isfinite(audio).all() and np.max(np.abs(audio)) > 0
    meta = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), frames=len(frames), samples=len(audio),
                start_s=start, end_s=end, pcm_sha256=hashlib.sha256(audio.astype("<f4").tobytes()).hexdigest())
    return frames, audio, meta


def compare(ref, test, r, t):
    x, a, _ = r
    y, b, _ = t
    delta = x.astype(np.float32) - y
    mse = np.square(delta).mean(dtype=np.float64)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    log = sp.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(ref), "-i", str(test),
                  "-filter_complex", "[0:v][1:v]ssim", "-an", "-f", "null", "-"],
                 stderr=sp.PIPE, check=True, text=True).stderr
    ssim = float(re.findall(r"All:([\d.]+)", log)[-1])
    energy = np.mean(a*a)
    noise = np.mean((a-b)**2)
    snr = 10 * math.log10(energy/noise) if noise else math.inf
    level = 10 * math.log10(np.mean(b*b)/energy)
    return dict(rgb_psnr_db=psnr if mse else "inf", ssim=ssim, audio_snr_db=snr if noise else "inf",
                audio_level_delta_db=level, different_frames=int(np.any(delta, axis=(1,2,3)).sum()),
                parity=bool(psnr >= 30 and ssim >= .95 and snr >= 20))


def measure():
    results = {}
    for prompt in ["panda", "city", "sea"]:
        paths = {m: root / m / (prompt+".mp4") for m in "ABC"}
        streams = {m: decode(p) for m, p in paths.items()}
        results[prompt] = dict(streams={m: r[2] for m, r in streams.items()})
        for i, j in itertools.combinations("ABC", 2):
            row = compare(paths[i], paths[j], streams[i], streams[j])
            results[prompt][i+j] = row
            print(prompt, i+j, row, flush=True)
    return results


if __name__ == "__main__":
    got = measure()
    expected = json.loads((root / "quality.json").read_text())
    for prompt, rows in got.items():
        for pair in ("AB", "AC", "BC"):
            for field, value in rows[pair].items():
                target = expected[prompt][pair][field]
                assert value == target or math.isclose(float(value), float(target), abs_tol=1e-3), (prompt, pair, field)
        for mode in "ABC":
            assert rows["streams"][mode]["sha256"] == expected[prompt]["streams"][mode]["sha256"]
    print("Signal metrics verified")
