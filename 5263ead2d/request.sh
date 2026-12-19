#!/bin/bash
set -eu
URL=${URL:-http://127.0.0.1:8095}
prompt=$(sed -n "s|^- ${3:-panda}: ||p" protocol.md)
test -n "$prompt"
curl --max-time 720 --noproxy "*" --fail -sS -X POST "$URL/v1/videos/sync" -H 'Accept: video/mp4' --form-string "prompt=$prompt" --form-string 'seconds=10' --form-string 'size=448x256' --form-string 'num_frames=125' --form-string 'fps=12.5' --form-string "num_inference_steps=${1:-100}" --form-string 'seed=42' --form-string 'extra_params={"resolution":"272p"}' --output "${2:-run_1.mp4}" -w '%{http_code} %{time_total}\n'
