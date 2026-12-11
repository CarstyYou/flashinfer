# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Kimi-K3 MoE tail with Runner-owned Routed and Shared scheduling."""

from dataclasses import dataclass
import math
from numbers import Real

import torch
import torch.distributed as dist

from flashinfer.comm.pcie_ipc_collectives._lifecycle import bind_stream
from flashinfer.utils import ceil_div
from .pcie_ipc import PcieIpcWorkspace, _PcieIpcRingWorkspace, _tensor_binding
from .latent_up_add import (
    CuteDslSm120LatentUpAddConfig,
    latent_up_add,
    compiled_kernel as _compiled_up_add,
)
from .add_rmsnorm_triton import (
    add_rmsnorm_triton,
    compiled_kernel as _compiled_add_rmsnorm,
)


@dataclass
class _KimiK3MoETailChunkResources:
    token_begin: int
    num_tokens: int
    local_num_tokens: int
    routed_comm: PcieIpcWorkspace | _PcieIpcRingWorkspace
    routed_peer_partial: torch.Tensor
    shared_comm: PcieIpcWorkspace | _PcieIpcRingWorkspace
    all_gather_comm: PcieIpcWorkspace | _PcieIpcRingWorkspace
    shared_peer_partial: torch.Tensor
    shared_ready: torch.Tensor
    normalized_routed: torch.Tensor
    local_output: torch.Tensor | None


class KimiK3MoETailWorkspace:
    """Caller-owned Routed/Shared/AG buffers and ordered tail execution resources."""

    def __init__(
        self,
        group,
        tokens,
        latent_size,
        hidden_size,
        *,
        enable_chunking,
        chunk_tokens=4096,
        device=None,
    ):
        if group is None or not dist.is_initialized():
            raise ValueError(
                "Kimi-K3 MoE tail requires an explicit initialized TP group"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("create the tail workspace outside CUDA Graph capture")
        self.group, self.rank = group, dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self._enable_chunking, self._shape = (
            enable_chunking,
            (tokens, latent_size, hidden_size),
        )
        self._channels, self._token_chunks = [], []
        self._closed = self._failed = False
        self._failed_inputs = self._bound_stream = None
        error = None
        try:
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if device is None
                else torch.device(device)
            )
            if self.device.type != "cuda":
                raise ValueError("Kimi-K3 MoE tail requires CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            if self.world_size not in (2, 4) or torch.cuda.get_device_capability(
                self.device
            ) != (12, 0):
                raise ValueError("current tail backend supports TP2 or TP4 on SM120")
            if type(enable_chunking) is not bool:
                raise ValueError("enable_chunking must be explicitly True or False")
            if any(type(value) is not int or value <= 0 for value in self._shape):
                raise ValueError(
                    "token and feature dimensions must be positive integers"
                )
            if tokens % self.world_size or latent_size % 64 or hidden_size % 128:
                raise ValueError(
                    "tokens must divide TP, L must divide64, H must divide128"
                )
            if enable_chunking:
                if type(chunk_tokens) is not int or chunk_tokens <= 0:
                    raise ValueError("chunk_tokens must be a positive integer")
                self._parts = tuple(
                    min(chunk_tokens, tokens - begin)
                    for begin in range(0, tokens, chunk_tokens)
                )
                if any(part % self.world_size for part in self._parts):
                    raise ValueError("each chunk must divide the current TP group")
            else:
                self._parts = (tokens,)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        PcieIpcWorkspace.agree(
            group,
            dict(
                tokens=tokens,
                latent_size=latent_size,
                hidden_size=hidden_size,
                enable_chunking=enable_chunking,
                chunk_tokens=chunk_tokens,
            ),
            error=error,
        )
        self._ring = self.world_size == 4 and not enable_chunking
        self._token_owner = (
            (self.rank + 1) % self.world_size if self._ring else self.rank
        )
        config = CuteDslSm120LatentUpAddConfig(
            peer_count=1 if self._ring else self.world_size - 1
        )
        self._shared_piece_rows, self._tile = config.shared_piece_rows, config.tile
        self._normalized_routed = self._local_output = None
        try:
            with torch.cuda.device(self.device):
                error = None
                try:
                    if not self._ring:
                        capacity = PcieIpcWorkspace.ready_capacity(self.world_size)
                        if any(
                            ceil_div(part // self.world_size, self._shared_piece_rows)
                            > capacity
                            for part in self._parts
                        ):
                            raise ValueError(
                                "token chunks exceed the Shared ready layout capacity"
                            )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                PcieIpcWorkspace.agree(group, dict(phase="transport"), error=error)
                error = None
                try:
                    self._normalized_routed = torch.empty(
                        (tokens // self.world_size, latent_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    if not self._ring:
                        self._local_output = torch.empty(
                            (tokens // self.world_size, hidden_size),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                    self._num_sms = torch.cuda.get_device_properties(
                        self.device
                    ).multi_processor_count
                    self._routed_push_stream = torch.cuda.Stream()
                    self._inputs_ready = torch.cuda.Event()
                    self._shared_push_stream = torch.cuda.Stream()
                    if self._ring:
                        self._routed_ready, self._shared_done = (
                            torch.cuda.Event(),
                            torch.cuda.Event(),
                        )
                    else:
                        self._routed_pushed, self._shared_retired = (
                            torch.cuda.Event(),
                            torch.cuda.Event(),
                        )
                        self._shared_retire_stream = torch.cuda.Stream()
                        self._gather_streams = [
                            torch.cuda.Stream() for _ in self._parts
                        ]
                        self._chunk_events = {
                            name: [torch.cuda.Event() for _ in self._parts]
                            for name in (
                                "shared_armed",
                                "norm_done",
                                "output_ready",
                                "gather_done",
                            )
                        }
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                PcieIpcWorkspace.agree(group, dict(phase="local buffers"), error=error)
                token_begin = local_begin = 0
                for num_tokens in self._parts:
                    channels = []
                    for width in (latent_size, hidden_size, hidden_size):
                        channel_type = (
                            _PcieIpcRingWorkspace if self._ring else PcieIpcWorkspace
                        )
                        channel = channel_type(
                            group, num_tokens * width, device=self.device
                        )
                        self._channels.append(channel)
                        channels.append(channel)
                    routed_comm, shared_comm, all_gather_comm = channels
                    rows = num_tokens // self.world_size
                    error = None
                    try:
                        ready = shared_comm.ready(
                            ceil_div(rows, self._shared_piece_rows)
                        )
                        routed_peer = routed_comm.peer(rows, latent_size)
                        shared_peer = shared_comm.peer(rows, hidden_size)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    PcieIpcWorkspace.agree(
                        group,
                        dict(phase="chunk buffers", token_begin=token_begin),
                        error=error,
                    )
                    self._token_chunks.append(
                        _KimiK3MoETailChunkResources(
                            token_begin,
                            num_tokens,
                            rows,
                            routed_comm,
                            routed_peer,
                            shared_comm,
                            all_gather_comm,
                            shared_peer,
                            ready,
                            self._normalized_routed.narrow(0, local_begin, rows),
                            None
                            if self._ring
                            else self._local_output.narrow(0, local_begin, rows),
                        )
                    )
                    token_begin += num_tokens
                    local_begin += rows
        except Exception:
            self.destroy()
            raise

    @property
    def enable_chunking(self):
        return self._enable_chunking

    @property
    def parts(self):
        return self._parts

    @property
    def closed(self):
        return self._closed

    def _check_tensor(self, tensor, shape):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != self.device
            or tensor.dtype != torch.bfloat16
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                "tail tensors must match prepared BF16 shapes, device, contiguity and16-byte alignment"
            )

    def _launch_grid(self, rows):
        return min(
            self._num_sms,
            ceil_div(rows, self._tile[0]) * ceil_div(self._shape[2], self._tile[1]),
        )

    def destroy(self):
        if self._closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("destroy tail workspace outside capture")
        self._failed = True
        while self._channels:
            self._channels[-1].destroy()
            self._channels.pop()
        self._token_chunks.clear()
        self._normalized_routed = self._local_output = None
        self._failed_inputs = self._bound_stream = None
        for name in (
            "_chunk_events",
            "_gather_streams",
            "_shared_push_stream",
            "_shared_retire_stream",
            "_inputs_ready",
            "_shared_retired",
            "_routed_push_stream",
            "_routed_pushed",
            "_routed_ready",
            "_shared_done",
        ):
            value = getattr(self, name, None)
            if isinstance(value, (list, dict)):
                value.clear()
            setattr(self, name, None)
        self._closed = True


def _bound_tensors(routed_partial, shared_partial, norm_weight, up_weight, out):
    return routed_partial, shared_partial, norm_weight, up_weight, out


class KimiK3MoETailRunner:
    """Schedule communication and tail computation after explicit build."""

    __slots__ = (
        "_workspace",
        "_routed_partial",
        "_shared_partial",
        "_norm_weight",
        "_up_weight",
        "_out",
        "_eps",
        "_bindings",
        "_record_inputs",
        "_built",
        "_routed_input_ready",
        "_ring_output",
    )

    def __init__(
        self,
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        *,
        workspace,
        eps=1e-5,
        routed_input_ready=None,
    ):
        self._workspace, self._routed_partial = workspace, routed_partial
        self._shared_partial, self._norm_weight = shared_partial, norm_weight
        self._up_weight, self._out, self._eps = up_weight, out, eps
        self._bindings = self._record_inputs = ()
        self._built = False
        self._routed_input_ready = routed_input_ready
        self._ring_output = None

    @property
    def workspace(self):
        return self._workspace

    @property
    def routed_partial(self):
        return self._routed_partial

    @property
    def shared_partial(self):
        return self._shared_partial

    @property
    def norm_weight(self):
        return self._norm_weight

    @property
    def up_weight(self):
        return self._up_weight

    @property
    def out(self):
        return self._out

    @property
    def eps(self):
        return self._eps

    @property
    def output(self):
        return self.out

    def build(self):
        """Collectively bind inputs and compile before capture or execution."""
        if not isinstance(self.workspace, KimiK3MoETailWorkspace):
            raise TypeError("workspace must be a KimiK3MoETailWorkspace")
        ws = self.workspace
        if ws.closed or ws._failed:
            raise RuntimeError("tail workspace is closed or failed")
        if self._built:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("build the tail runner outside CUDA Graph capture")
        shared_partial, norm_weight, up_weight, out = (
            self.shared_partial,
            self.norm_weight,
            self.up_weight,
            self.out,
        )
        eps = self.eps
        ring_output = None
        error = None
        try:
            if (
                isinstance(eps, bool)
                or not isinstance(eps, Real)
                or not math.isfinite(eps)
                or eps <= 0
            ):
                raise ValueError("eps must be positive and finite")
            eps = float(eps)
            tokens, latent_size, hidden_size = ws._shape
            for tensor, shape in (
                (self.routed_partial, (tokens, latent_size)),
                (shared_partial, (tokens, hidden_size)),
                (norm_weight, (latent_size,)),
                (up_weight, (hidden_size, latent_size)),
                (out, (tokens, hidden_size)),
            ):
                ws._check_tensor(tensor, shape)
            if self._routed_input_ready is not None and not isinstance(
                self._routed_input_ready, torch.cuda.Event
            ):
                raise TypeError("routed_input_ready must be a CUDA event or None")
            tensors = _bound_tensors(
                self.routed_partial, shared_partial, norm_weight, up_weight, out
            )
            pointer = out.untyped_storage().data_ptr()
            if any(t.untyped_storage().data_ptr() == pointer for t in tensors[:-1]):
                raise ValueError("tail output must not alias readonly inputs")
            bindings = tuple(_tensor_binding(t) for t in tensors)
            record, seen = [], set()
            for tensor in tensors:
                pointer = tensor.untyped_storage().data_ptr()
                if pointer not in seen:
                    seen.add(pointer)
                    record.append(tensor)
            record = tuple(record)
            with torch.cuda.device(ws.device):
                if ws._ring:
                    ring_output = out.narrow(
                        0,
                        ws._token_owner * ws._token_chunks[0].local_num_tokens,
                        ws._token_chunks[0].local_num_tokens,
                    )
                for chunk in ws._token_chunks:
                    _, local_routed = self._routed_views(chunk)
                    _compiled_add_rmsnorm(
                        local_routed,
                        chunk.routed_peer_partial,
                        norm_weight,
                        chunk.normalized_routed,
                        eps=eps,
                    )
                    _, shared = self._shared_views(chunk)
                    _compiled_up_add(
                        chunk.normalized_routed,
                        up_weight,
                        shared,
                        chunk.shared_peer_partial,
                        chunk.shared_ready,
                        ring_output if ws._ring else chunk.local_output,
                        grid=ws._launch_grid(chunk.local_num_tokens),
                    )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        PcieIpcWorkspace.agree(
            ws.group, dict(phase="build tail runner", eps=eps), error=error
        )
        self._eps = eps
        self._bindings, self._record_inputs = bindings, record
        self._ring_output = ring_output
        self._built = True

    def _require_built(self):
        if not self._built:
            raise RuntimeError(
                "KimiK3MoETailRunner.build() must be called before execution"
            )

    def _routed_views(self, chunk):
        routed_input = self.routed_partial.narrow(
            0, chunk.token_begin, chunk.num_tokens
        )
        return routed_input, routed_input.narrow(
            0,
            self.workspace._token_owner * chunk.local_num_tokens,
            chunk.local_num_tokens,
        )

    def _shared_views(self, chunk):
        shared_input = self.shared_partial.narrow(
            0, chunk.token_begin, chunk.num_tokens
        )
        return shared_input, shared_input.narrow(
            0,
            self.workspace._token_owner * chunk.local_num_tokens,
            chunk.local_num_tokens,
        )

    def _run_ring_tail(self):
        ws = self.workspace
        chunk = ws._token_chunks[0]
        routed_input, local_routed = self._routed_views(chunk)
        shared_input, local_shared = self._shared_views(chunk)
        caller = torch.cuda.current_stream(ws.device)
        chunk.shared_comm.clear_ready()
        ws._inputs_ready.record(caller)
        with torch.cuda.stream(ws._routed_push_stream):
            ws._routed_push_stream.wait_event(ws._inputs_ready)
            if self._routed_input_ready is not None:
                ws._routed_push_stream.wait_event(self._routed_input_ready)
            chunk.routed_comm.push_partial(routed_input)
            ws._routed_ready.record()
        with torch.cuda.stream(ws._shared_push_stream):
            ws._shared_push_stream.wait_event(ws._inputs_ready)
            chunk.shared_comm.push_partial(
                shared_input, ready=chunk.shared_ready, ready_rows=ws._shared_piece_rows
            )
            ws._shared_done.record()
        caller.wait_event(ws._routed_ready)
        add_rmsnorm_triton(
            local_routed,
            chunk.routed_peer_partial,
            self.norm_weight,
            chunk.normalized_routed,
            eps=self.eps,
        )
        latent_up_add(
            chunk.normalized_routed,
            self.up_weight,
            local_shared,
            chunk.shared_peer_partial,
            chunk.shared_ready,
            self._ring_output,
            grid=ws._launch_grid(chunk.local_num_tokens),
        )
        chunk.all_gather_comm.all_gather(self.out)
        caller.wait_event(ws._shared_done)
        chunk.routed_comm.retire(routed_input)
        chunk.shared_comm.retire(shared_input)

    def _run_chunk_pipeline(self):
        ws = self.workspace
        caller = torch.cuda.current_stream(ws.device)
        for stream in (
            ws._shared_push_stream,
            ws._shared_retire_stream,
            *ws._gather_streams,
        ):
            stream.wait_event(ws._inputs_ready)
        with torch.cuda.stream(ws._shared_push_stream):
            for index, chunk in enumerate(ws._token_chunks):
                shared_input, _ = self._shared_views(chunk)
                chunk.shared_comm.push_shared(
                    shared_input, ws._shared_piece_rows, publish_kernel=False
                )
                ws._chunk_events["shared_armed"][index].record()
        if self._routed_input_ready is not None:
            caller.wait_event(self._routed_input_ready)
        for index, chunk in enumerate(ws._token_chunks):
            routed_input, local_routed = self._routed_views(chunk)
            shared_input, local_shared = self._shared_views(chunk)
            chunk.routed_comm.wait_routed_ready(routed_input)
            add_rmsnorm_triton(
                local_routed,
                chunk.routed_peer_partial,
                self.norm_weight,
                chunk.normalized_routed,
                eps=self.eps,
            )
            ws._chunk_events["norm_done"][index].record()
            chunk.routed_comm.consumed(routed_input)
            caller.wait_event(ws._chunk_events["shared_armed"][index])
            latent_up_add(
                chunk.normalized_routed,
                self.up_weight,
                local_shared,
                chunk.shared_peer_partial,
                chunk.shared_ready,
                chunk.local_output,
                grid=ws._launch_grid(chunk.local_num_tokens),
            )
            ws._chunk_events["output_ready"][index].record()
            with torch.cuda.stream(ws._gather_streams[index]):
                ws._gather_streams[index].wait_event(
                    ws._chunk_events["output_ready"][index]
                )
                chunk.all_gather_comm.all_gather(
                    chunk.local_output,
                    self.out.narrow(0, chunk.token_begin, chunk.num_tokens),
                )
                ws._chunk_events["gather_done"][index].record()
            with torch.cuda.stream(ws._shared_retire_stream):
                ws._shared_retire_stream.wait_event(
                    ws._chunk_events["output_ready"][index]
                )
                chunk.shared_comm.retire_shared(shared_input)
        ws._shared_retired.record(ws._shared_retire_stream)
        for event in (*ws._chunk_events["gather_done"], ws._shared_retired):
            caller.wait_event(event)

    def forward(self):
        self._require_built()
        ws = self.workspace
        if ws.closed or ws._failed:
            raise RuntimeError("tail workspace is closed or failed")
        if any(channel.closed for channel in ws._channels):
            raise RuntimeError("tail communication workspace is closed")
        tensors = _bound_tensors(
            self.routed_partial,
            self.shared_partial,
            self.norm_weight,
            self.up_weight,
            self.out,
        )
        if tuple(_tensor_binding(t) for t in tensors) != self._bindings:
            raise ValueError("tail tensor bindings changed; build a new runner")
        with torch.cuda.device(ws.device):
            ws._bound_stream = bind_stream(
                ws.device, ws._bound_stream, "Kimi-K3 MoE tail"
            )
            caller = torch.cuda.current_stream(ws.device)
            for tensor in self._record_inputs:
                tensor.record_stream(caller)
            try:
                if ws._ring:
                    self._run_ring_tail()
                else:
                    ws._inputs_ready.record(caller)
                    with torch.cuda.stream(ws._routed_push_stream):
                        ws._routed_push_stream.wait_event(ws._inputs_ready)
                        if self._routed_input_ready is not None:
                            ws._routed_push_stream.wait_event(self._routed_input_ready)
                        for chunk in ws._token_chunks:
                            routed_input, _ = self._routed_views(chunk)
                            chunk.routed_comm.push_routed(routed_input)
                        ws._routed_pushed.record()
                    self._run_chunk_pipeline()
                    caller.wait_event(ws._routed_pushed)
                    for chunk in ws._token_chunks:
                        routed_input, _ = self._routed_views(chunk)
                        chunk.routed_comm.retire(routed_input)
            except Exception:
                ws._failed = True
                ws._failed_inputs = (self.routed_partial, tensors)
                raise
        return self.out

    __call__ = forward


def kimi_k3_moe_tail(
    routed_partial,
    shared_partial,
    norm_weight,
    up_weight,
    out,
    *,
    workspace,
    eps=1e-5,
    routed_input_ready=None,
):
    """Build and execute an eager tail invocation."""
    runner = KimiK3MoETailRunner(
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
    return runner.forward()
