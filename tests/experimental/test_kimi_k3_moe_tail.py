# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 TP2/TP4 tail numerics, token chunks and ordered Graph replay."""

from datetime import timedelta
import importlib
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = [pytest.mark.node_exclusive]


def _require_sm120(world_size):
    if torch.cuda.device_count() < world_size or any(
        torch.cuda.get_device_capability(i) != (12, 0) for i in range(world_size)
    ):
        pytest.skip(f"requires {world_size} SM120 GPUs")
    from flashinfer.cute_dsl import is_cute_dsl_available

    if (
        not is_cute_dsl_available()
        or torch.version.cuda is None
        or int(torch.version.cuda.split(".")[0]) < 13
    ):
        pytest.skip("requires CuTe DSL and CUDA 13 or later")


def _assert_accuracy(actual, expected):
    actual, expected = actual.float(), expected.float()
    atol = max(0.05, 1.5 * max(expected.std().item(), 0.01))
    absolute = (actual - expected).abs()
    assert (
        (absolute < atol) | (absolute / (expected.abs() + 1e-8) < 0.5)
    ).float().mean().item() >= 0.97
    a, b = actual.double(), expected.double()
    denominator = (a * a + b * b).sum().item()
    difference = (
        0.0 if denominator == 0 else 1.0 - 2.0 * (a * b).sum().item() / denominator
    )
    assert difference <= 5e-3


def _ring_sum_reference(parts):
    world_size = len(parts)
    rows = parts[0].shape[0] // world_size
    shards = []
    for owner in range(world_size):
        partial = parts[owner].narrow(0, owner * rows, rows)
        for step in range(1, world_size):
            partial = (
                partial.float()
                + parts[(owner + step) % world_size]
                .narrow(0, owner * rows, rows)
                .float()
            ).bfloat16()
        shards.append(partial)
    return torch.cat(shards)


def _reference(routed, shared, gamma, weight, *, ring=False):
    world_size = dist.get_world_size()
    rs, ss = (
        [torch.empty_like(routed) for _ in range(world_size)],
        [torch.empty_like(shared) for _ in range(world_size)],
    )
    dist.all_gather(rs, routed)
    dist.all_gather(ss, shared)
    r = (
        _ring_sum_reference(rs) if ring else torch.stack(rs).float().sum(0).bfloat16()
    ).float()
    norm = (
        r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()
    ).bfloat16()
    return (
        (norm.float() @ weight.float().t())
        + (
            _ring_sum_reference(ss)
            if ring
            else torch.stack(ss).float().sum(0).bfloat16()
        ).float()
    ).bfloat16()


def _worker(rank, address, world_size):
    from flashinfer.kimi_k3_moe_tail import (
        create_kimi_k3_moe_tail_workspace,
        prepare_kimi_k3_moe_tail,
        kimi_k3_moe_tail,
    )

    torch.cuda.set_device(rank)
    importlib.import_module("flashinfer.experimental.kimi_k3_moe_tail")
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=address,
        timeout=timedelta(seconds=120),
    )
    try:
        tokens, latent_size, hidden_size = 11 * world_size, 128, 128
        gen = torch.Generator(device="cuda").manual_seed(19 + rank)
        routed = (
            torch.randn(
                (tokens, latent_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.125
        )
        shared = (
            torch.randn(
                (tokens, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.125
        )
        common = torch.Generator().manual_seed(7)
        gamma = torch.rand(latent_size, generator=common).bfloat16().cuda() + 0.5
        weight = (
            (torch.randn(hidden_size, latent_size, generator=common) / latent_size**0.5)
            .bfloat16()
            .cuda()
        )
        inputs = routed, shared, gamma, weight
        for chunk_tokens in (0, -2, True, 3):
            with pytest.raises(ValueError):
                create_kimi_k3_moe_tail_workspace(
                    dist.group.WORLD,
                    tokens,
                    latent_size,
                    hidden_size,
                    enable_chunking=True,
                    chunk_tokens=chunk_tokens,
                )
        for enable_chunking, chunk_tokens, expected_parts in (
            (False, 5 * world_size, (tokens,)),
            (True, 16 * world_size, (tokens,)),
            (True, 6 * world_size, (6 * world_size, 5 * world_size)),
            (True, 5 * world_size, (5 * world_size, 5 * world_size, world_size)),
            (
                True,
                3 * world_size,
                (3 * world_size, 3 * world_size, 3 * world_size, 2 * world_size),
            ),
        ):
            ring = world_size == 4 and not enable_chunking
            ws = create_kimi_k3_moe_tail_workspace(
                dist.group.WORLD,
                tokens,
                latent_size,
                hidden_size,
                enable_chunking=enable_chunking,
                chunk_tokens=chunk_tokens,
            )
            graph = None
            try:
                assert ws.parts == expected_parts
                out = torch.empty_like(shared)
                source_stream = torch.cuda.Stream()
                source_inputs_ready, source_ready = (
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )

                def record_source_ready():
                    source_inputs_ready.record()
                    with torch.cuda.stream(source_stream):
                        source_stream.wait_event(source_inputs_ready)
                        source_ready.record()

                record_source_ready()
                actual = kimi_k3_moe_tail(
                    routed,
                    shared,
                    gamma,
                    weight,
                    out,
                    workspace=ws,
                    routed_input_ready=source_ready,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    actual, _reference(*inputs, ring=ring), rtol=0.02, atol=0.008
                )
                if ring:
                    _assert_accuracy(actual, _reference(*inputs))
                runner = prepare_kimi_k3_moe_tail(
                    routed,
                    shared,
                    gamma,
                    weight,
                    out,
                    workspace=ws,
                    routed_input_ready=source_ready,
                )
                source_inputs_ready.record()
                with torch.cuda.stream(source_stream):
                    source_stream.wait_event(source_inputs_ready)
                    routed.mul_(0.75)
                    source_ready.record()
                runner.forward()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    out, _reference(*inputs, ring=ring), rtol=0.02, atol=0.008
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    record_source_ready()
                    runner()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(out).all().item()
                for scale in (0.5, -0.75):
                    routed.mul_(scale)
                    shared.mul_(scale)
                    saved = tuple(t.clone() for t in inputs)
                    expected = _reference(*inputs, ring=ring)
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.008)
                    assert all(
                        torch.equal(x, y) for x, y in zip(inputs, saved, strict=True)
                    )
                    outputs = [torch.empty_like(out) for _ in range(world_size)]
                    dist.all_gather(outputs, out)
                    assert all(torch.equal(outputs[0], item) for item in outputs[1:])
                graph = None
                if not enable_chunking:
                    other_out = torch.empty_like(out)
                    other_runner = prepare_kimi_k3_moe_tail(
                        *inputs,
                        other_out,
                        workspace=ws,
                        routed_input_ready=source_ready,
                    )
                    other_runner.build()
                    expected = _reference(*inputs, ring=ring)
                    for active, untouched in (
                        (runner, other_out),
                        (other_runner, out),
                        (runner, other_out),
                    ):
                        active.out.fill_(float("nan"))
                        untouched.fill_(17)
                        record_source_ready()
                        active()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            active.out, expected, rtol=0.02, atol=0.008
                        )
                        assert torch.all(untouched == 17).item()
                    graphs = []
                    for active in (runner, other_runner):
                        replay = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(replay):
                            record_source_ready()
                            active()
                        graphs.append(replay)
                    for index in (0, 1, 0):
                        active = (runner, other_runner)[index]
                        untouched = (other_out, out)[index]
                        active.out.fill_(float("nan"))
                        untouched.fill_(17)
                        graphs[index].replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            active.out, expected, rtol=0.02, atol=0.008
                        )
                        assert torch.all(untouched == 17).item()
                    graphs.clear()
                    replay = None
                ws.destroy()
                with pytest.raises(RuntimeError, match="closed"):
                    runner()
            finally:
                graph = None
                ws.destroy()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_kimi_k3_moe_tail(tmp_path, monkeypatch, world_size):
    _require_sm120(world_size)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    context = mp.spawn(
        _worker,
        args=("file://" + str(tmp_path / "group"), world_size),
        nprocs=world_size,
        join=False,
    )
    deadline = time.monotonic() + 600
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Kimi-K3 MoE tail TP{world_size} replay exceeded600 seconds"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join()


@pytest.mark.parametrize("peer_count", [1, 3])
def test_latent_compute_ops(peer_count, cuda_matmul_flags):
    _require_sm120(1)
    cuda_matmul_flags(allow_tf32=False)
    from flashinfer.experimental.kimi_k3_moe_tail.latent_up_add import (
        latent_up_add,
        compiled_kernel,
    )
    from flashinfer.experimental.kimi_k3_moe_tail.add_rmsnorm_triton import (
        add_rmsnorm_triton,
    )

    device = torch.device("cuda", 1 if torch.cuda.device_count() > 1 else 0)
    with torch.cuda.device(0):
        local = torch.randn((3, 128), dtype=torch.bfloat16, device=device) * 0.125
        peer = (
            torch.randn(
                (peer_count * local.shape[0], local.shape[1]),
                dtype=local.dtype,
                device=device,
            )
            * 0.125
        )
        gamma = torch.ones(128, dtype=torch.bfloat16, device=device)
        weight = torch.randn((128, 128), dtype=torch.bfloat16, device=device) * 0.125
        shared_local, shared_peer = torch.randn_like(local), torch.randn_like(peer)
        ready = torch.ones((peer_count, 1), dtype=torch.int32, device=device)
        normalized, output = torch.empty_like(local), torch.empty_like(local)
        add_rmsnorm_triton(local, peer, gamma, normalized, eps=1e-5)
        latent_up_add(
            normalized, weight, shared_local, shared_peer, ready, output, grid=1
        )
        assert torch.cuda.current_device() == 0
        reduced = (
            (local.float() + peer.view(peer_count, *local.shape).float().sum(0))
            .bfloat16()
            .float()
        )
        expected_norm = (
            reduced
            * torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-5)
            * gamma.float()
        ).bfloat16()
        expected = (
            (expected_norm.float() @ weight.float().t())
            + (
                shared_local.float()
                + shared_peer.view(peer_count, *local.shape).float().sum(0)
            )
            .bfloat16()
            .float()
        ).bfloat16()
        torch.testing.assert_close(normalized, expected_norm, rtol=0.02, atol=0.008)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.008)
        with pytest.raises(ValueError, match="matching"):
            add_rmsnorm_triton(local, peer[:-1], gamma, normalized, eps=1e-5)
        storage = torch.empty(local.numel() + 1, dtype=local.dtype, device=local.device)
        shifted = storage[1:].view_as(local)
        with pytest.raises(ValueError, match="aligned"):
            compiled_kernel(
                shifted, weight, shared_local, shared_peer, ready, output, grid=1
            )
