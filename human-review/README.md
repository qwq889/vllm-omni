# Human A/V review · all off vs all five enabled

Three anonymous submissions ([23](23.json), [56](56.json), [88 corrected](88.json)) cover nine paired judgments of six [original videos](../README.md#original-outputs). The three prompts share seed 42. All A clips and panda G use e1c5075cb. Tram and coast G use 38334762b with a different device allocation. These are retrospective observations on the combined configuration.

## Corrected results

Each side received six integer scores from 1 (unusable) to 5 (natural and meeting the prompt). Each dimension averages nine paired ratings. The overall mean weights all 54 ratings per side equally. Differences use unrounded means. Preference was explicitly selected, independently of scores.

| Dimension | Off (A) | All on (G) | G − A |
|---|---:|---:|---:|
| Prompt and action | 4.556 | 4.444 | -0.111 |
| Visual structure | 4.333 | 4.667 | +0.333 |
| Motion stability | 4.333 | 4.556 | +0.222 |
| Audio naturalness | 4.778 | 4.556 | -0.222 |
| Sound-event match | 4.667 | 4.667 | 0.000 |
| A/V sync | 4.667 | 4.667 | 0.000 |
| Overall | 4.556 | 4.593 | +0.037 |

| Scene | A | G | G − A | G preferred / tie / A preferred |
|---|---:|---:|---:|---:|
| Panda | 4.611 | 4.667 | +0.056 | 0 / 3 / 0 |
| Rainy tram | 4.611 | 4.444 | -0.167 | 1 / 1 / 1 |
| Coast | 4.444 | 4.667 | +0.222 | 2 / 1 / 0 |
| All | 4.556 | 4.593 | +0.037 | 3 / 5 / 1 |

No issue flags were selected. The tram received the lowest G mean. Audio naturalness fell 0.333 points for panda and tram and was unchanged for coast. Five of nine judgments were ties. The results do not establish a preference advantage or perceptual equivalence.

## Correction after unblinding

After initial analysis the author relayed a correction from reviewer 88. Right-side audio naturalness should be 5 for all three clips. Panda and tram already had 5. Only coast, right side (G), field r3 changed from 4 to 5. Compare [original export](88-original.json) with [corrected copy](88.json). No other field or preference changed. G overall moved from 4.574 to 4.593 and the audio naturalness gap from −0.333 to −0.222.

Applying the earlier screening thresholds descriptively, each dimension requires mean G − A ≥ −0.25 across scenes, ≥ −0.5 in every scene and G ≥ 3 in each scene. Five of six dimensions met these cutoffs before correction and six after. The abbreviated protocol omitted duplicate and reversed quality controls. A full acceptance decision cannot be inferred.

## Method and reproduction

The quick-ag-v1 interface concealed configuration labels, shuffled scene order and varied left/right assignment by anonymous ID. Each record flags both sides as played through with sound. The exports do not establish assessor independence, prior familiarity, listening equipment or expertise. No isolated feature ratings were collected. Three scenes with one seed each limit generalization.

[Clip IDs and SHA-256](clips.json) map each side to a source MP4. In each submission l0–l5 and r0–r5 follow the six dimensions above. Preference values 左, 相当 and 右 mean left, tie and right. 无 means no reported issue. [Paired records, original and corrected statistics](results.json) include scene-level scores and preferences.

From the evidence root, use Python 3.10+ to verify the six MP4 hashes, the single-field correction, scores and counts. Node.js optionally replays the original presentation schedule.

```bash
python3 human-review/verify.py
node human-review/schedule.js
```
