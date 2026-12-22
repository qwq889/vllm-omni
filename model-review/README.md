# MAGI-2 Preview · preliminary model review of 15 distinct clips

[Per-clip ratings and timestamps](scores.csv) · [Original anonymous notes in Chinese](blind-scores.csv) · [Signal measurements](signals.csv) · [21 source MP4s](../README.md#original-outputs) · [Three-scene comparisons](../scenes-38334762b/README.md)

**One AI model performed a visual screen. Human perceptual acceptance remains open.** The model sampled frames approximately once a second and revisited selected moments more densely. It did not watch every frame in real time or hear the audio. Audio naturalness, sound-event correctness and audiovisual synchronization are NA. They contribute no scores. The model had prior project context. Clip labels were hidden during scoring, and the configuration mapping was read afterwards. This is a retrospective single-reviewer assessment.

There are 15 distinct files across three prompts. For each prompt E (BF16 RMSNorm alone) and F (overlap alone) have the same bytes as A and add no independent observations. The original benchmark files use e1c5075cb. All-on tram and coast use the 38334762b code on a different run and device allocation. Each prompt used seed 42 and 100 steps. The follow-up [67049d47c](https://github.com/qwq889/vllm-omni/commit/67049d47c7dce5f21305cd2e124219157497eea5) changes only the NPU recipe.

## Visual observations

Score each dimension from 1 (unusable), 2 (distracting), 3 (noticeable but usable), 4 (minor issue) to 5 (natural and meets the prompt). Average each dimension across three scenes with equal weight, then average the three dimensions using unrounded values. Prompt measures visible subject and action, structure measures visual detail and shape, motion measures continuity.

| Group | Prompt | Structure | Motion | Visual mean | Difference from A |
|---|---:|---:|---:|---:|---:|
| A · off | 4.33 | 3.67 | 3.67 | 3.89 | — |
| B · PRE | 4.33 | 3.33 | 3.33 | 3.67 | −0.22 |
| C · POST | 4.33 | 3.33 | 3.67 | 3.78 | −0.11 |
| D · Sinkhorn | 4.33 | 3.33 | 3.33 | 3.67 | −0.22 |
| G · all five | 4.33 | 4.00 | 3.67 | 4.00 | +0.11 |

The small mean differences cannot establish improvement, equivalence or causality. Three candidate scenes scored one point below A on at least one dimension. Prioritize these for human review.

- [Sinkhorn tram](../originals/D/city.mp4) vs [A](../originals/A/city.mp4), 3.5–6.5 s. Cab junction is difficult to track. A second vehicle may be passing.
- [PRE coast](../originals/B/sea.mp4) vs [A](../originals/A/sea.mp4), 7.2–7.8 s. Bird outlines overlap in spray, possibly due to occlusion.
- [POST panda](../originals/C/panda.mp4) vs [A](../originals/A/panda.mp4), 5.5–6.8 s. The mouth-to-cup connection bends and thickens. A also shows some stretching.

The original [signal screen](../scenes-38334762b/screen.csv) had 0/12 joint passes. The [operator FP64 comparison](../accuracy-38334762b/README.md) covers panda only. Neither result settles human preferences.

## Objective checks

FFmpeg 9.0.2 decoded 125 frames per clip and the first 441,000 stereo sample pairs at 44.1 kHz. No sample reached absolute amplitude 1. No interior 100 ms non-overlapping window fell below −80 dBFS RMS. Only the opening 100 ms of each tram clip crossed that threshold. No consecutive decoded grayscale frames were identical. These checks cannot rule out audible distortion, wrong bell counts, unnatural sound or sync errors. The threshold measures window RMS rather than peak amplitude.

From the evidence root run `python3 model-review/verify.py` for IDs, hashes and score arithmetic. To reproduce [signal extraction](signals.py), add `--decode` with NumPy and imageio-ffmpeg installed. Matching the decoder build matters. Recalculation cannot validate the subjective ratings.

## Recipe validation

Windows, pre-commit 4.7.0, on the exact documentation change in 67049d47c. [Recipe only](recipe-only.log) passed 10 hooks with 19 no-match skips. [All 15 PR files](recipe-precommit.log) passed 21 hooks with 8 no-match skips. Both returned 0. The [Linux repository-wide comparison](../linux-precommit/README.md) remains historical.
