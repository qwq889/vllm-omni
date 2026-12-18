#!/bin/bash
# MAGI-2 Preview NPU serving — feat/magi2-features-pure 分支（worktree: vllm-omni-iso）
# env 完全复刻 serve_B（2026-12-14 生成 视频融合后/ 基准的全开配置），仅代码源换成纯净分支
set -x
REPO_DIR=/home/j00944320/work/code/vllm-omni-min
MODEL_PATH=/home/j00944320/data/models/MAGI-2-preview
OUTPUT_DIR=/home/j00944320/data/magi2-output
# 2026-12-16: 卡1/4被他人100%占用, 卡2有他人进程, 卡6有RAS前科; 选空闲的 0,3,5,7
NPU_DEVICES=1,2,4,6
PORT=8095
PY=/data2/j00944320/ptfix-venv/bin/python
MAGI2_SP=/data2/j00944320/magi2-venv/lib/python3.11/site-packages
CANN_HOME=/home/j00944320/work/Ascend/cann-9.3.0

mkdir -p "$OUTPUT_DIR"

export ASCEND_TOOLKIT_HOME="$CANN_HOME" ASCEND_HOME_PATH="$CANN_HOME"
export LD_LIBRARY_PATH="$CANN_HOME/lib64:$CANN_HOME/lib64/plugin/opskernel:$CANN_HOME/runtime/lib64/stub:$LD_LIBRARY_PATH"
export ASCEND_AICPU_PATH="$CANN_HOME" ASCEND_OPP_PATH="$CANN_HOME/opp" TOOLCHAIN_HOME="$CANN_HOME/toolkit"
export PYTHONPATH="$REPO_DIR:$MAGI2_SP:$CANN_HOME/python/site-packages"
export VLLM_TARGET_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"
export VLLM_PLUGINS=ascend
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export CPATH=/data2/j00944320/py311dev/root/usr/include/python3.11

# ===== serve_B 基准 env（全开：SK+POST+PRE+RMS+OVL+CCU）=====
export MAGI2_DETERMINISTIC=0
export MAGI2_FUSED_GATE_UP_GMM=0
export MAGI2_NPU_MHC_SINKHORN=1
export MAGI2_NPU_MHC_POST=1
export MAGI2_NPU_MHC_PRE=1
export MAGI2_NPU_ADD_RMS_NORM_CAST=1
export MAGI2_MHC_GATE_IMPL=eager
export MAGI2_FUSED_MHC_MIX=0
export MAGI2_ULYSSES_OVERLAP_CHUNKS=2
export MAGI2_EP_CCU_SCHED=1
export MAGI2_NPU_PROFILE_STEPS=0

cd "$REPO_DIR"
export MAGI2_ULYSSES_OVERLAP_CHECK=1
exec "$PY" -c "from vllm.entrypoints.cli.main import main; main()" serve "$MODEL_PATH" --omni \
  --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --enforce-eager --host 127.0.0.1 --port "$PORT" \
  --stage-init-timeout 3600 --init-timeout 3600 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}'
