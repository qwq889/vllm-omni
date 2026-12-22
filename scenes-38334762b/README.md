# MAGI-2 Preview · three-scene follow-up

[Rainy tram MP4](../originals/G/city.mp4) · [Rocky coast MP4](../originals/G/sea.mp4) · [Hashes](media.sha256) · [Panda MP4](../originals/G/panda.mp4) · [Prompts](../prompts.txt) · [All 12 comparisons](screen.csv)

The additional all-on runs used the [38334762b code](https://github.com/qwq889/vllm-omni/commit/38334762bbcacbe1db8f74d2aa5ab2ea11cefe55), checked by matching the [tested patch digest](../accuracy-38334762b/revision.json). One resident BF16 eager TP1/SP4 service on Ascend 950DT devices 2/3/4/5 generated city then sea with all five switches on and MAGI2_NORM_ROPE off. Seed 42, 100 steps, 448×256, 125 frames at 12.5 fps, 10 s stereo. These instrumented requests provide output and numerical checks only. All latency, memory and profiling data remain from e1c5075cb.

## Operator checks against eager

[Original criteria and panda FP64 analysis](../accuracy-38334762b/README.md) · [City summary](city/summary.csv) · [City by layer](city/by-layer.csv) · [Sea summary](sea/summary.csv) · [Sea by layer](sea/by-layer.csv)

For each scene, the probe compared identical operands at steps 1/10/25/50/75/90/100, zero-based layers 2/20/37, attention and MLP, across four ranks. Each output has 168 full tensors per scene. The fused result drove denoising. Each rank recorded 72 successful PRE, 80 POST and 80 Sinkhorn calls in each of 100 forwards. The table reports passing tensors and element violations against eager.

| Scene | PRE BF16 input | POST BF16 | Sinkhorn FP32 | Sinkhorn maximum absolute error |
|---|---:|---:|---:|---:|
| Panda | 118/168 · 2,152 | 14/168 · 536,455 | 168/168 · 0 | 4.32e-7 |
| Rainy tram | 111/168 · 2,888 | 11/168 · 533,166 | 168/168 · 0 | 4.17e-7 |
| Rocky coast | 111/168 · 2,722 | 12/168 · 485,516 | 168/168 · 0 | 4.77e-7 |

All sampled outputs were finite. PRE FP32 post coefficients and gated residuals each passed 504/504. Sinkhorn passed 504/504 across 59,721,312 elements with atol 1e-4 and rtol 0.002. The BF16 input and output checks use atol 0.01, rtol 0.016 and relative L2 ≤0.005. One violating element fails a tensor. PRE and POST had BF16 violations on all scenes. Only panda has a separate FP64 attribution. Finite errors on other inputs remain possible.

## Audio and video against all-off A

A, B, C, D and the G panda file come from e1c5075cb. G city and sea use the newer code and a different device allocation and run block. Interpret them as cross-revision comparisons. The new panda capture was byte-identical to the historical G file. Each prompt counts once.

The exploratory screen requires RGB PSNR ≥30 dB and RGB SSIM ≥0.95 for video and waveform SNR ≥20 dB for audio. Each cell lists PSNR / SSIM / SNR. The CSV additionally reports the RMS change in dB and candidate file hashes.

| Enabled | Panda | Rainy tram | Rocky coast |
|---|---:|---:|---:|
| B · PRE | 23.04 / 0.8320 / 10.43 | 20.75 / 0.7212 / 11.40 | 29.22 / 0.9169 / 20.34 |
| C · POST | 20.16 / 0.7660 / 1.78 | 19.60 / 0.6701 / 7.02 | 27.96 / 0.9064 / 22.02 |
| D · Sinkhorn | 24.18 / 0.8708 / 12.47 | 21.32 / 0.7615 / 11.41 | 29.88 / 0.9275 / 20.51 |
| G · All five | 17.25 / 0.6077 / 6.78 | 18.75 / 0.6375 / 12.55 | 28.16 / 0.9131 / 20.92 |

Video passed 0/3 and audio 1/3 (sea) for each of B, C, D and G. None of the 12 pairs passed both. Similarity to one reference waveform and pixel sequence cannot determine which sample people prefer. Perceptual acceptance remains open.

## Verification

Run the following from the evidence root with Python 3.10+.

    python3 verify.py
    python3 accuracy-38334762b/verify.py
    python3 scenes-38334762b/verify.py

The first command verifies the manifest and reconstructs the historical 19 outputs. All 21 originals are directly available under originals. The third command rebuilds the new operator tables from compressed per-rank logs in temporary storage and checks the recorded media decisions and hashes.

To decode all pairs again, install NumPy and provide FFmpeg on PATH or via imageio-ffmpeg, then run `python3 scenes-38334762b/screen.py`. Compare recomputed.csv with screen.csv. The published run used FFmpeg 9.0.2, RGB24 for PSNR, planar GBR for SSIM and the first 441,000 stereo samples at 44.1 kHz. RGB conversion can vary with FFmpeg builds. The original quality-combined.csv remains unchanged.

For new captures put the [probe directory](hook) on PYTHONPATH, set RUN_LOG to a writable directory with city and sea subdirectories, and write the active scene name to the file named scene there before each serial request. Use the same setup and prompts above.
