#!/bin/bash
set -eu
: "${MODEL_PATH:?Set MODEL_PATH to the MAGI-2 checkpoint}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,3,5,7}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export VLLM_TARGET_DEVICE=npu VLLM_PLUGINS=ascend VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
PORT=${PORT:-8095}
set -a
source "$(dirname "$0")/590f0193b/${1:?Use on or off}/flags.env"
set +a
exec "$PY" -c "from vllm.entrypoints.cli.main import main; main()" serve "$MODEL_PATH" --omni \
  --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --enforce-eager --host 127.0.0.1 --port "$PORT" \
  --stage-init-timeout 3600 --init-timeout 3600 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}'
