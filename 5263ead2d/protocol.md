# MAGI-2 input packing review and Sinkhorn ablation

Plan recorded before measurements. Four Ascend 950DT devices (0/2/4/6), TP1/SP4, 448x256, 12.5 fps, 125 frames, 10 s, seed 42, 100 steps, one request at a time. Same weights and local vLLM compatibility patch throughout. Start each server fresh and discard one 11-step panda warmup. Use the same flags for B and C except MAGI2_NPU_MHC_SINKHORN.

| Block | Mode | Panda timings | Extra sample(s) |
| --- | --- | --- | --- |
| B1 | seven enabled, Sinkhorn off | 1-3 | city |
| C1 | all eight enabled | 1-3 | city |
| A | all off | 1-5 | city, sea |
| C2 | all eight enabled | 4-5 | sea |
| B2 | seven enabled, Sinkhorn off | 4-5 | sea |

- panda: A panda drinking coffee in a cafe in Paris, animated style
- city: A yellow tram rounds a bend on a rainy city street at dusk, reflections in wet pavement, a bell rings twice and wheels rattle.
- sea: A continuous wide shot of waves breaking on a rocky shore, white spray, seabirds passing overhead, with surf and wind.

Only panda runs contribute to HTTP and engine statistics. Compare A to C for the combined effect and B to C for the effect of enabling the complete Sinkhorn path, including its check. Compare both block directions. Report results even if slower.

Predefined checks: byte-identical MP4 for every C panda vs archived head_on and every A panda vs archived head_off. Require successful decode, 125 frames at 12.5 fps, 448x256, stereo 44100 Hz audio, start within one frame of zero and end within one frame of ten seconds for each stream. For each prompt, screen paired outputs against strict signal parity (RGB PSNR >= 30 dB, SSIM >= 0.95, decoded waveform SNR >= 20 dB). Report audio RMS level difference too. These are exploratory signal similarity thresholds chosen for this run, not calibrated perceptual or production acceptance criteria. Failure means no parity claim. Identical signals have infinite SNR or PSNR. No prompt averaging can hide a failed threshold.
