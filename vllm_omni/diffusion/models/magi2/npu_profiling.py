# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in torch_npu profiling for the MAGI-2 Preview pipeline.

Enabled by setting ``MAGI2_NPU_PROFILE_STEPS`` to the number of denoising
steps to capture (e.g. ``10``). ``MAGI2_NPU_PROFILE_SKIP`` (default ``1``)
denoising steps run unprofiled first: profiling HCCL's AICPU comm-init tasks
from process start crashes them on this stack, so the first step lets the
collectives initialize before collection begins. Only SP rank 0 captures.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_DIR = "/home/j00944320/data/magi2-output/npu_profile"

_state = {
    "prof": None,
    "skipped": 0,
    "captured": 0,
    "steps": 0,
    "skip": 0,
}


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, str(default)) or 0))
    except (TypeError, ValueError):
        return default


def _profile_steps() -> int:
    return _env_int("MAGI2_NPU_PROFILE_STEPS", 0)


def _profile_skip() -> int:
    return _env_int("MAGI2_NPU_PROFILE_SKIP", 1)


def _is_rank_zero() -> bool:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return False
    except Exception:
        pass
    return True


def start() -> None:
    """Begin capturing NPU ops (no-op unless enabled)."""
    steps = _profile_steps()
    if steps <= 0 or _state.get("prof") is not None or not _is_rank_zero():
        return
    try:
        from torch_npu.profiler import (
            AiCMetrics,
            ProfilerActivity,
            ProfilerLevel,
            _ExperimentalConfig,
            profile,
        )

        # AIC-metric collection instruments AICPU tasks and is observed to
        # crash HCCL's AICPU comm kernels (RunAicpuCommInit) on this stack;
        # plain op timing (Level0, no metrics) is enough for operator stats.
        exp = _ExperimentalConfig(profiler_level=ProfilerLevel.Level0, aic_metrics=AiCMetrics.AiCoreNone)
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            experimental_config=exp,
        )
        prof.__enter__()
        _state["prof"] = prof
        _state["captured"] = 0
        _state["steps"] = steps
        logger.info("[magi2-profile] capturing %d denoising steps", steps)
    except Exception as exc:  # profiling must never break serving
        logger.warning("[magi2-profile] failed to start profiler: %s", exc)
        _state["prof"] = None


def step() -> None:
    """Called after each denoising iteration.

    The first ``MAGI2_NPU_PROFILE_SKIP`` iterations run unprofiled so HCCL
    comm state settles; profiling then starts for ``MAGI2_NPU_PROFILE_STEPS``
    iterations and exports as soon as the cap is reached.
    """
    if _state.get("prof") is None:
        skip = _state["skip"] or _profile_skip()
        if skip <= 0:
            start()
            return
        _state["skipped"] += 1
        if _state["skipped"] >= skip:
            _state["skip"] = skip
            start()
        return
    _state["captured"] += 1
    if _state["captured"] >= _state["steps"]:
        stop()


def stop() -> None:
    """Finalize and export the trace + CANN operator CSVs."""
    prof = _state.get("prof")
    if prof is None:
        return
    _state["prof"] = None
    captured = _state["captured"]
    out_dir = os.environ.get("MAGI2_NPU_PROFILE_DIR", DEFAULT_PROFILE_DIR)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        out_dir = "."
    trace_path = os.path.join(out_dir, f"magi2_trace_{captured}steps_{os.getpid()}.json")
    try:
        prof.__exit__(None, None, None)
        prof.export_chrome_trace(trace_path)
        logger.info("[magi2-profile] trace saved: %s (captured %d denoise steps)", trace_path, captured)
    except Exception as exc:
        logger.warning("[magi2-profile] export failed: %s", exc)


__all__ = ["start", "step", "stop"]
