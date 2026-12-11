# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Experimental Kimi-K3 MoE tail communication/computation overlap on SM120."""

from typing import Any, Optional

import torch

from .api_logging import flashinfer_experimental_api

_FEATURE = "SM120 Kimi-K3 MoE tail"


def _backend(backend: str):
    if backend != "sm12x":
        raise ValueError("the Kimi-K3 MoE tail supports backend='sm12x'")
    from .experimental import kimi_k3_moe_tail

    return kimi_k3_moe_tail


@flashinfer_experimental_api(feature=_FEATURE)
def create_kimi_k3_moe_tail_workspace(
    group: Any,
    tokens: int,
    latent_size: int,
    hidden_size: int,
    *,
    enable_chunking: bool,
    chunk_tokens: int = 4096,
    device: Optional[torch.device] = None,
    backend: str = "sm12x",
) -> Any:
    """Collectively create reusable TP2/TP4 PCIe tail resources on SM120.

    Every rank of the explicit initialized ``group`` must construct, build,
    invoke and destroy workspaces in the same order. Inputs and outputs are
    contiguous BF16 tensors; tokens must be divisible by TP, latent width must be a multiple of
    64, and hidden width must be a multiple of 128. CUDA 13+ and CuTe DSL are required.

    ``enable_chunking=False`` processes all tokens together. TP4 uses CE ring
    communication and TP2 uses direct peer communication. Explicit chunking
    uses the direct path for both TP degrees, including a single chunk.
    Every chunk, including the short final chunk, must be divisible by TP.

    Create outside CUDA Graph capture and call ``destroy()`` collectively
    before destroying the group. A workspace is ordered, mutable collective
    state: serialize all uses, use one workspace per eager stream, and do not
    replay graphs or launch host threads concurrently on the same workspace.
    """
    return _backend(backend).KimiK3MoETailWorkspace(
        group,
        tokens,
        latent_size,
        hidden_size,
        enable_chunking=enable_chunking,
        chunk_tokens=chunk_tokens,
        device=device,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def prepare_kimi_k3_moe_tail(
    routed_partial: torch.Tensor,
    shared_partial: torch.Tensor,
    norm_weight: torch.Tensor,
    up_weight: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: Any,
    eps: float = 1e-5,
    routed_input_ready: Optional[torch.cuda.Event] = None,
    backend: str = "sm12x",
) -> Any:
    """Collectively prepare a graph-safe tail runner for fixed tensor bindings.

    ``routed_partial`` is BF16 ``[T, L]`` and ``shared_partial`` is BF16
    ``[T, H]``. The replicated BF16 weights have shapes ``[L]`` and ``[H, L]``.
    Caller-owned BF16 ``out[T, H]`` must not alias inputs. All tensors must be
    contiguous, on the workspace device, and 16-byte aligned.

    The runner computes a BF16 routed reduction, RMSNorm with ``eps``, dense
    up-projection with FP32 accumulation, a BF16 shared reduction and Add,
    and AllGather of the BF16 output. Ring transport rounds BF16 partials at
    each hop; direct transport accumulates peer planes in the consumers.
    Output is replicated on every rank without repeated up-projection work.

    Build outside capture. Calling the returned runner launches on the
    current stream and returns ``out``. Ordered CUDA Graph replay supports
    changed input values at the original addresses. Rebinding tensors
    requires a new runner; several runners may use one workspace serially.
    ``routed_input_ready`` optionally delays Routed push until that CUDA event;
    Shared push remains independent, and its ready flags gate only UpAdd's
    Shared consumer, not the GEMM mainloop.
    """
    runner = _backend(backend).KimiK3MoETailRunner(
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        workspace=workspace,
        eps=eps,
        routed_input_ready=routed_input_ready,
    )
    runner.build()
    return runner


@flashinfer_experimental_api(feature=_FEATURE)
def kimi_k3_moe_tail(
    routed_partial: torch.Tensor,
    shared_partial: torch.Tensor,
    norm_weight: torch.Tensor,
    up_weight: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: Any,
    eps: float = 1e-5,
    routed_input_ready: Optional[torch.cuda.Event] = None,
    backend: str = "sm12x",
) -> torch.Tensor:
    """Build and run an eager tail call; prepare a runner before Graph capture."""
    return _backend(backend).kimi_k3_moe_tail(
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        workspace=workspace,
        eps=eps,
        routed_input_ready=routed_input_ready,
    )


__all__ = [
    "create_kimi_k3_moe_tail_workspace",
    "prepare_kimi_k3_moe_tail",
    "kimi_k3_moe_tail",
]
