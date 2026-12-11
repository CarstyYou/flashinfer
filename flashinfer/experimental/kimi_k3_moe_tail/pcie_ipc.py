# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Ordered TP2/TP4 PCIe IPC transport for MoE tail consumers."""

import functools
import hashlib

import torch
import torch.distributed as dist

from flashinfer.jit import env as jit_env
from flashinfer.jit.core import current_compilation_context, gen_jit_spec
from flashinfer.comm.cuda_ipc import create_shared_buffer, free_shared_buffer
from flashinfer.comm.dlpack_utils import pack_strided_memory
from flashinfer.comm.pcie_ipc_collectives._lifecycle import (
    bind_stream,
    joint_check,
    release_workspace,
)


@functools.cache
def _spec(*, ring=False):
    source = jit_env.FLASHINFER_CSRC_DIR / "kimi_k3_moe_tail.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    name = "kimi_k3_moe_tail_sm120_ring_ipc" if ring else "kimi_k3_moe_tail_sm120_ipc"
    return gen_jit_spec(
        name + "_" + digest,
        [source],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[12]
        ),
        extra_ldflags=["-lcuda"],
        extra_include_paths=[
            jit_env.FLASHINFER_CSRC_DIR,
            jit_env.FLASHINFER_CSRC_DIR.parent / "include",
        ],
    )


@functools.cache
def _module():
    return _spec().build_and_load()


@functools.cache
def _ring_module(device_index):
    with torch.cuda.device(device_index):
        module = _spec(ring=True).build_and_load()
        if module.ring_configure_comm_carveout() != 100:
            raise RuntimeError(
                "ring communication Shared-memory preference was not applied"
            )
        return module


class PcieIpcWorkspace:
    """Ordered, non-concurrent IPC slab with collective construction and destruction."""

    @staticmethod
    def agree(group, parameters, *, error=None):
        if not dist.is_initialized():
            raise ValueError("initialize the TP group before preparing IPC")
        joint_check(
            group,
            dist.get_world_size(group),
            dict(parameters, error=error),
            "preparing the tail",
            collective_name="TP PCIe IPC",
        )

    @staticmethod
    def ready_capacity(world_size):
        return _module().ready_slots(world_size)

    def __init__(self, group, max_numel, *, device=None, _ring=False):
        if not dist.is_initialized():
            raise ValueError("initialize the TP group before preparing IPC")
        self.group = group
        self.world_size, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self._handle = self._ipc_ptrs = None
        self._streams = {}
        self._views = {}
        self._ready_chunks = 0
        error = None
        try:
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if device is None
                else torch.device(device)
            )
            if self.device.type != "cuda":
                raise ValueError("TP PCIe IPC requires CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            if self.world_size not in (2, 4) or torch.cuda.get_device_capability(
                self.device
            ) != (12, 0):
                raise ValueError("TP PCIe IPC requires TP2 or TP4 on SM120")
            if (
                isinstance(max_numel, bool)
                or not isinstance(max_numel, int)
                or max_numel <= 0
            ):
                raise ValueError("max_numel must be a positive integer")
            if type(_ring) is not bool:
                raise ValueError("internal ring selection must be boolean")
            if max_numel % (64 * self.world_size):
                raise ValueError(
                    "each fixed-capacity peer shard must be128-byte aligned"
                )
            self.max_numel = max_numel
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        joint_check(
            group,
            self.world_size,
            dict(error=error, max_numel=max_numel, ring=_ring),
            "validating arguments",
            collective_name="TP PCIe IPC",
        )
        with torch.cuda.device(self.device):
            error = None
            try:
                self._module = _ring_module(self.device.index) if _ring else _module()
                nbytes = self._module.pcie_ipc_workspace_size(
                    self.world_size, max_numel, 2, 16
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            joint_check(
                group,
                self.world_size,
                dict(error=error),
                "loading the transport",
                collective_name="TP PCIe IPC",
            )
            self._ipc_ptrs = create_shared_buffer(nbytes, group=group)
            error = None
            try:
                self._handle = self._module.pcie_ipc_init(
                    self._ipc_ptrs, self.rank, max_numel, 2, 16
                )
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            try:
                joint_check(
                    group,
                    self.world_size,
                    dict(error=error),
                    "binding the transport",
                    collective_name="TP PCIe IPC",
                )
            except Exception:
                self.destroy()
                raise

    def _validate_tensor(self, tensor):
        if self._handle is None:
            raise RuntimeError("TP PCIe IPC workspace is closed")
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != self.device
            or tensor.dtype != torch.bfloat16
            or tensor.ndim != 2
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
            or not 0 < tensor.numel() <= self.max_numel
        ):
            raise ValueError(
                "TP PCIe IPC requires a prepared contiguous aligned BF16 matrix"
            )

    def _check(self, tensor, role):
        self._validate_tensor(tensor)
        self._streams[role] = bind_stream(
            self.device, self._streams.get(role), "TP PCIe " + role
        )

    @property
    def closed(self):
        return self._handle is None

    @property
    def max_ready_chunks(self):
        return self.ready_capacity(self.world_size)

    def peer(self, rows, width):
        if (
            self._handle is None
            or min(rows, width) <= 0
            or rows * width * self.world_size != self.max_numel
        ):
            raise ValueError("invalid peer view")
        key = rows, width
        if key not in self._views:
            pointer = self._module.receive_scratch(self._handle)
            self._views[key] = pack_strided_memory(
                pointer,
                width * 2,
                width * 2,
                (self.world_size - 1) * rows,
                torch.uint16,
                self.device.index,
                owner=self,
            ).view(torch.bfloat16)
        return self._views[key]

    def ready(self, chunks):
        if self._handle is None or not 0 < chunks <= self.max_ready_chunks:
            raise ValueError("Shared ready count exceeds the IPC slab")
        self._ready_chunks = chunks
        pointer = self._module.shared_ready_pointer(self._handle)
        return pack_strided_memory(
            pointer,
            4,
            128,
            (self.world_size - 1) * chunks,
            torch.int32,
            self.device.index,
            owner=self,
        )

    def push_routed(self, inp):
        self._check(inp, "send")
        self._module.routed_push(self._handle, inp)

    def wait_routed_ready(self, inp):
        self._check(inp, "receive")
        self._module.wait_routed_ready(self._handle, inp)

    def consumed(self, anchor):
        self._check(anchor, "consumed")
        self._module.publish_consumed(self._handle, anchor)

    def retire(self, anchor):
        self._check(anchor, "retire")
        self._module.retire_routed(self._handle, anchor)

    def push_shared(self, inp, chunk_rows, *, publish_kernel):
        self._check(inp, "shared")
        if (
            inp.shape[0] % self.world_size
            or inp.numel() != self.max_numel
            or chunk_rows <= 0
            or (inp.shape[0] // self.world_size + chunk_rows - 1) // chunk_rows
            != self._ready_chunks
        ):
            raise ValueError("Shared input disagrees with its prepared pieces")
        function = (
            self._module.shared_push_kernel
            if publish_kernel
            else self._module.shared_push
        )
        function(self._handle, inp, chunk_rows)

    def wait_shared_ready(self, anchor, piece):
        self._check(anchor, "shared_consumer")
        if not 0 <= piece < self._ready_chunks:
            raise ValueError("Shared piece is outside the prepared region")
        self._module.wait_shared_ready(self._handle, anchor, self._ready_chunks, piece)

    def retire_shared(self, anchor):
        self._check(anchor, "shared_retire")
        self._module.shared_retire(self._handle, anchor)

    def all_gather(self, inp, out):
        self._check(inp, "all_gather")
        if (
            out.device != self.device
            or out.dtype != inp.dtype
            or not out.is_contiguous()
            or out.shape != (self.world_size * inp.shape[0], inp.shape[1])
            or out.data_ptr() % 16
            or out.numel() != self.max_numel
            or out.untyped_storage().data_ptr() == inp.untyped_storage().data_ptr()
        ):
            raise ValueError(
                "all-gather output must be distinct, aligned and rank-major"
            )
        self._module.all_gather(self._handle, inp, out)

    def destroy(self):
        self._views.clear()
        release_workspace(
            self,
            dispose=getattr(getattr(self, "_module", None), "pcie_ipc_dispose", None),
            free=free_shared_buffer,
        )


class _PcieIpcRingWorkspace:
    def __init__(self, group, max_numel, *, device=None):
        self._storage = PcieIpcWorkspace(group, max_numel, device=device, _ring=True)
        self._views = {}
        self._work = self._ready_backing = self._ready = None

    @property
    def closed(self):
        return self._storage.closed

    def peer(self, rows, width):
        storage = self._storage
        if (
            storage.closed
            or min(rows, width) <= 0
            or rows * width * storage.world_size != storage.max_numel
        ):
            raise ValueError("invalid ring peer view")
        key = rows, width
        if key not in self._views:
            if self._work is None and storage.world_size > 2:
                self._work = torch.empty(
                    storage.max_numel, device=storage.device, dtype=torch.bfloat16
                )
            pointer = storage._module.ring_final_partial_pointer(storage._handle)
            self._views[key] = pack_strided_memory(
                pointer,
                width * 2,
                width * 2,
                rows,
                torch.uint16,
                storage.device.index,
                owner=self,
            ).view(torch.bfloat16)
        return self._views[key]

    def ready(self, chunks):
        if self.closed or type(chunks) is not int or chunks <= 0:
            raise ValueError("invalid ring ready count")
        if self._ready is not None:
            if self._ready.shape[0] != chunks:
                raise ValueError("ring ready layout is already prepared")
            return self._ready
        self._ready_backing = torch.empty(
            (chunks, 32), device=self._storage.device, dtype=torch.int32
        )
        self._ready = self._ready_backing[:, :1]
        return self._ready

    def clear_ready(self):
        if self.closed or self._ready is None:
            raise RuntimeError("prepare ring ready flags before execution")
        self._storage._module.ring_clear_shared_ready(self._ready)

    def push_partial(self, inp, *, ready=None, ready_rows=512):
        storage = self._storage
        storage._check(inp, "ring_partial_push")
        if not self._views or (storage.world_size > 2 and self._work is None):
            raise RuntimeError("prepare the ring peer view before execution")
        work = inp if storage.world_size == 2 else self._work
        if ready is None:
            storage._module.ring_partial_push(storage._handle, inp, work)
        else:
            if ready is not self._ready:
                raise ValueError("ring push must use its prepared ready flags")
            storage._module.ring_shared_partial_push(
                storage._handle, inp, work, ready, ready_rows
            )

    def all_gather(self, out):
        self._storage._check(out, "ring_all_gather")
        self._storage._module.ring_all_gather(self._storage._handle, out)

    def retire(self, anchor):
        self._storage._check(anchor, "ring_retire")
        self._storage._module.ring_partial_retire(self._storage._handle, anchor)

    def destroy(self):
        self._views.clear()
        self._storage.destroy()
        self._work = self._ready_backing = self._ready = None


def _tensor_binding(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )
