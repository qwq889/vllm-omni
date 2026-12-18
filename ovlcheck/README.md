OVL bit-exact guard exercised on device at the submitted head (2ff13389b)

Config: all six switches on + MAGI2_ULYSSES_OVERLAP_CHECK=1 (export placed
before exec in launch_on_check.sh; the set -x trace in serve_head_on_check.log
records the export twice). 4x Ascend 950DT (cards 1/2/4/6), same
prompt/seed=42/100-step/448x256/272p as the archived benchmark.

Result: two fresh 100-step runs reproduce the archived head_on output
bit-for-bit (sha256 4516c9dca4b8d73283feb9faae735fe10551e29219d63243910a2c84928d7c02,
identical to every archived head_on run), and the guard logged zero
"differs from plain" warnings - the overlap path matched the plain path
bit-exactly for every layout encountered, with no fallback.

Peak HBM during this session (npu-smi 2 s polling, cards 1/2/4/6):
88.2 / 87.7 / 87.5 / 87.7 GB of 96 GB - within the previously reported
head_on envelope (87.6-88.0 GB), confirming the re-enabled SK fused op and
the active guard do not raise the peak.
