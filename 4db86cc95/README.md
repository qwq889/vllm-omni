# Previous replay at 4db86cc95e518f2758f9822f362562c005efc68c

Both files are the complete 100-step outputs captured on 2026-12-18, before restoration of the dynamic guard. Git can deduplicate identical files. Each run used a fresh TP1/SP4 server, one 11-step warmup and the same prompt and seed. The older client log calls its artifact on.mp4. It is named run_1.mp4 here. In bf16-off the RMSNorm input flag was unset (default off). Flags come from the launch scripts. The all-eight directory also contains per-process checks. These single runs only check reproducibility.

Run `python3 reassemble.py` at the branch root to reconstruct and verify each original MP4. Identical outputs share a single set of lossless 80 KiB parts. The file compatibility.sha256 identifies the local vLLM 0.32 patch and the patched file contents, excluding the private patch itself.
