#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Recompute PSNR between decoded RGB frames of the benchmark output videos.

Usage:
    python psnr_check.py <ffmpeg-binary> [> psnr_results.txt]

Compares every base run against the matching head_off / head_on run:
    base/run_N.mp4  vs  head_off/run_N.mp4   (N = 1..8)
    base/run_N.mp4  vs  head_on/run_N.mp4    (N = 1..10)

Decoding both sides of a pair with the same ffmpeg build yields identical
RGB when the encoded streams are bit-identical (PSNR = inf).
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

FFMPEG = sys.argv[1] if len(sys.argv) > 1 else "ffmpeg"
ROOT = Path(__file__).resolve().parent


def decode(path: Path) -> np.ndarray:
    proc = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"frame payload mismatch: {a.shape} vs {b.shape}")
    if np.array_equal(a, b):
        return float("inf")
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10.0 * math.log10(255.0**2 / mse)


def main() -> None:
    rows = []
    for group, count in (("head_off", 8), ("head_on", 10)):
        values = []
        for n in range(1, count + 1):
            base = decode(ROOT / "base" / f"run_{n}.mp4")
            head = decode(ROOT / group / f"run_{n}.mp4")
            value = psnr(base, head)
            values.append(value)
            shown = "inf (bit-identical)" if math.isinf(value) else f"{value:.2f} dB"
            print(f"base/run_{n}.mp4 vs {group}/run_{n}.mp4  frames={len(base) // (448 * 256 * 3)}  PSNR={shown}")
        finite = [v for v in values if math.isfinite(v)]
        if finite:
            print(
                f"  {group} vs base: {len(finite)}/{len(values)} pairs differ, "
                f"mean PSNR {sum(finite) / len(finite):.2f} dB, "
                f"min {min(finite):.2f} dB, max {max(finite):.2f} dB"
            )
        else:
            print(f"  {group} vs base: all {len(values)} pairs bit-identical (PSNR = inf)")
        rows.append((group, values))

    for group, values in rows:
        if all(math.isinf(v) for v in values):
            print(f"RESULT {group}: bit-identical to base for every pair")


if __name__ == "__main__":
    main()
