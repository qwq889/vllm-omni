# Original MAGI-2 Preview outputs

![A, both off, beside D, BF16 RMSNorm and Ulysses overlap](A-vs-D.gif)

The silent, looping preview above pairs the first measured requests from A and D at 12.5 fps for 10 seconds. The GIF uses a reduced color palette. Compare the MP4 files themselves for byte equality or to hear the audio.

These paths contain the unmodified MP4 returned for each request. [Manifest](manifest.csv) lists the size and SHA-256 for each file. Git stores identical content only once.

| Group | Timed examples | Separate profile |
|---|---|---|
| A · both off | [A1](timing/A/1.mp4) | [A](profiling/A/1.mp4) |
| B · BF16 RMSNorm | [B2, run 1](timing/B2/1.mp4) · [B3, run 1](timing/B3/1.mp4) | [B](profiling/B/1.mp4) |
| C · Ulysses overlap | [C1](timing/C/1.mp4) | [C](profiling/C/1.mp4) |
| D · both on | [D1](timing/D/1.mp4) | [D](profiling/D/1.mp4) |

All 25 timed files and all four 100-step profiling outputs are byte-identical to A1, including their audio tracks. The five 100-step timing warm-ups are also provided, excluded from timing statistics. The shorter profiling warm-ups are excluded. Each 100-step file has 1,090,187 bytes and SHA-256 `258c1f32dc2284eca5c08dd10966a4b790b038b6f69615135988afeb424a74fe`.

One 10-second, 448 × 256, 125-frame H.264 video with stereo 44.1 kHz AAC audio represents this fixed prompt and seed. This check does not establish parity for other inputs or platforms.
