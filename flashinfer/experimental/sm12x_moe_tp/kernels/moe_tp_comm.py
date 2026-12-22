# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Packed BF16 PCIe IPC communication helpers."""

import enum

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T
from flashinfer.utils import ceil_div


@dsl_user_op
def gmem_to_rmem(address, *, loc=None, ip=None):
    value = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value()],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def rmem_to_gmem(address, a, b, c, d, *, volatile=True, loc=None, ip=None):
    instruction = "st.volatile.global.v4.b32" if volatile else "st.global.v4.b32"
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (address, a, b, c, d)],
        instruction + " [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_bf16x2(a, b, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(), b.ir_value()],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def encode_zero(word, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [word.ir_value()],
            "{ .reg .b32 lo, hi; .reg .pred p, q; "
            "and.b32 lo, $1, 0xffff; and.b32 hi, $1, 0xffff0000; "
            "setp.eq.u32 p, lo, 0; setp.eq.u32 q, hi, 0; "
            "@p or.b32 lo, lo, 0x8000; @q or.b32 hi, hi, 0x80000000; "
            "or.b32 $0, hi, lo; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def has_zero(a, b, c, d):
    lo = cutlass.Int32(0xFFFF)
    return (
        ((a & lo) == 0)
        | ((a >> 16) == 0)
        | ((b & lo) == 0)
        | ((b >> 16) == 0)
        | ((c & lo) == 0)
        | ((c >> 16) == 0)
        | ((d & lo) == 0)
        | ((d >> 16) == 0)
    )


@dsl_user_op
def add_completion(pointer, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [pointer.toint().ir_value()],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


IPC_BAR_ID = 4
HIER_AR_THRESH_PACKS = 32768 // 16


class TpCollective(enum.Enum):
    ALL_REDUCE = enum.auto()
    REDUCE_SCATTER = enum.auto()


class CuteDslSm120PcieTpComm:
    def __init__(
        self,
        grid_x,
        release_columns,
        power_two_layout,
        world_size=4,
        *,
        collective: TpCollective,
        num_warps=1,
        hier_2x2=False,
    ):
        assert type(world_size) is int and world_size in (2, 4)
        if not isinstance(collective, TpCollective):
            raise ValueError("collective must be a TpCollective")
        self.collective = collective
        self.do_gather = collective is TpCollective.ALL_REDUCE
        self.check_push_credit = collective is TpCollective.REDUCE_SCATTER
        self.world_size = world_size
        self.one_shot_ar = world_size == 2 and collective is TpCollective.ALL_REDUCE
        self.one_shot_rs = (
            world_size in (2, 4) and collective is TpCollective.REDUCE_SCATTER
        )
        self.hier_tp4_ar = (
            bool(hier_2x2) and world_size == 4 and collective is TpCollective.ALL_REDUCE
        )
        assert grid_x > 0 and release_columns > 0 and release_columns % 128 == 0
        assert num_warps > 0 and num_warps & (num_warps - 1) == 0
        self.num_warps = num_warps
        self.ipc_threads = num_warps * 32
        self.grid_x = grid_x
        self.release_packs = release_columns // 8
        assert self.release_packs & (self.release_packs - 1) == 0
        self.release_shift = self.release_packs.bit_length() - 1
        self.power_two_layout = power_two_layout

    @cute.jit
    def make_params(self, shared, rank):
        i32 = cutlass.Int32
        rows, row_packs = (
            i32(cute.size(shared, mode=[0])),
            i32(cute.size(shared, mode=[1]) >> 3),
        )
        if cutlass.const_expr(self.one_shot_ar or self.hier_tp4_ar):
            num_bands = ceil_div(row_packs, i32(self.release_packs))
            return (rows, row_packs, num_bands)
        owner_rows = ceil_div(rows, i32(self.world_size))
        valid_rows = max(i32(0), min(owner_rows, rows - rank * owner_rows))
        last_band = ceil_div(row_packs, i32(self.release_packs)) - i32(1)
        tail_packs = row_packs - last_band * i32(self.release_packs)
        band_packs = min(row_packs, i32(self.release_packs))
        band = cute.FastDivmodDivisorV2(
            rows * band_packs, is_power_of_2=self.power_two_layout
        )
        owned_band = cute.FastDivmodDivisorV2(
            max(valid_rows, i32(1)) * band_packs, is_power_of_2=self.power_two_layout
        )
        tail = cute.FastDivmodDivisorV2(tail_packs, is_power_of_2=self.power_two_layout)
        owner = cute.FastDivmodDivisorV2(
            owner_rows * row_packs, is_power_of_2=self.power_two_layout
        )
        owner_base = (
            rank.to(cutlass.Int64)
            * owner_rows.to(cutlass.Int64)
            * row_packs.to(cutlass.Int64)
        )
        return (
            row_packs,
            rows * row_packs,
            owner_rows,
            valid_rows * row_packs,
            last_band,
            band,
            owned_band,
            tail,
            owner,
            owner_base,
        )

    @cute.jit
    def _wait_band_ready(self, ready, band, call_epoch, ipc_tid):
        if ipc_tid == cutlass.Int32(0):
            while (
                cute.arch.load(
                    ready.iterator + band,
                    cutlass.Int32,
                    sem="relaxed",
                    scope="gpu",
                )
                != call_epoch
            ):
                pass
            _ = cute.arch.load(
                ready.iterator + band,
                cutlass.Int32,
                sem="acquire",
                scope="gpu",
            )
        if cutlass.const_expr(self.num_warps > 1):
            cute.arch.barrier(barrier_id=IPC_BAR_ID, number_of_threads=self.ipc_threads)
        else:
            cute.arch.sync_warp()

    @cute.jit
    def _row_col_in_band(self, local_idx, band_cols, full_band):
        i32 = cutlass.Int32
        row, col_p = i32(0), i32(0)
        if full_band:
            row = local_idx >> i32(self.release_shift)
            col_p = local_idx & i32(self.release_packs - 1)
        else:
            row = local_idx // band_cols
            col_p = local_idx - row * band_cols
        return row, col_p

    @cute.jit
    def _band_byte_ofs(
        self, local_idx, col_pack_begin, band_cols, full_band, row_packs64
    ):
        i64 = cutlass.Int64
        row, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
        phys = row.to(i64) * row_packs64 + (col_pack_begin + col_p).to(i64)
        return phys * i64(16)

    @cute.jit
    def _run_one_shot_ar(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank, params
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows, row_packs, num_bands = params
        bidx, _, _ = cute.arch.block_idx()
        local_warp = cute.arch.warp_idx() & i32(self.num_warps - 1)
        ipc_tid = local_warp * i32(32) + cute.arch.lane_idx()

        max_band_packs = rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            peer = rank ^ i32(1)
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(2) * rank_stride
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)
            peer_write_base = peers[peer].to(i64) + (
                stage + rank.to(i64) * rank_stride
            ) * i64(16)
            local_poll_base = peers[rank].to(i64) + (
                stage + peer.to(i64) * rank_stride
            ) * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                band_packs = rows * band_cols
                full_band = band_cols == i32(self.release_packs)
                for local_idx in cutlass.range(tid, band_packs, stride):
                    byte_ofs = self._band_byte_ofs(
                        local_idx, col_pack_begin, band_cols, full_band, row_packs64
                    )
                    a0, a1, a2, a3 = gmem_to_rmem(routed_base + byte_ofs)
                    b0, b1, b2, b3 = gmem_to_rmem(shared_base + byte_ofs)
                    l0 = add_bf16x2(a0, b0)
                    l1 = add_bf16x2(a1, b1)
                    l2 = add_bf16x2(a2, b2)
                    l3 = add_bf16x2(a3, b3)
                    rmem_to_gmem(
                        peer_write_base + byte_ofs,
                        encode_zero(l0),
                        encode_zero(l1),
                        encode_zero(l2),
                        encode_zero(l3),
                        volatile=True,
                    )
                    poll_addr = local_poll_base + byte_ofs
                    p0, p1, p2, p3 = gmem_to_rmem(poll_addr)
                    while has_zero(p0, p1, p2, p3):
                        p0, p1, p2, p3 = gmem_to_rmem(poll_addr)
                    rmem_to_gmem(
                        out_base + byte_ofs,
                        add_bf16x2(l0, p0),
                        add_bf16x2(l1, p1),
                        add_bf16x2(l2, p2),
                        add_bf16x2(l3, p3),
                        volatile=False,
                    )
                    rmem_to_gmem(
                        poll_addr, i32(0), i32(0), i32(0), i32(0), volatile=True
                    )

    @cute.jit
    def _run_one_shot_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(2))
        own_row_begin = rank * owner_rows
        own_rows = max(i32(0), min(owner_rows, rows - own_row_begin))
        peer = rank ^ i32(1)
        peer_row_begin = peer * owner_rows
        peer_rows = max(i32(0), min(owner_rows, rows - peer_row_begin))

        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.num_warps > 1):
            local_warp = cute.arch.warp_idx() & i32(self.num_warps - 1)
            ipc_tid = local_warp * i32(32) + cute.arch.lane_idx()
        else:
            ipc_tid = cute.arch.lane_idx()

        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(2) * rank_stride
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)
            peer_write_base = peers[peer].to(i64) + (
                stage + rank.to(i64) * rank_stride
            ) * i64(16)
            local_poll_base = peers[rank].to(i64) + (
                stage + peer.to(i64) * rank_stride
            ) * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)
            own_row_begin64 = own_row_begin.to(i64)
            peer_row_begin64 = peer_row_begin.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)
                peer_packs = peer_rows * band_cols
                own_packs = own_rows * band_cols
                loop_packs = max(peer_packs, own_packs)

                for local_idx in cutlass.range(tid, loop_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    col64 = (col_pack_begin + col_p).to(i64)

                    if local_idx < peer_packs:
                        peer_byte_ofs = (
                            (peer_row_begin64 + local_r.to(i64)) * row_packs64 + col64
                        ) * i64(16)
                        a0, a1, a2, a3 = gmem_to_rmem(routed_base + peer_byte_ofs)
                        b0, b1, b2, b3 = gmem_to_rmem(shared_base + peer_byte_ofs)
                        rmem_to_gmem(
                            peer_write_base + peer_byte_ofs,
                            encode_zero(add_bf16x2(a0, b0)),
                            encode_zero(add_bf16x2(a1, b1)),
                            encode_zero(add_bf16x2(a2, b2)),
                            encode_zero(add_bf16x2(a3, b3)),
                            volatile=True,
                        )

                    if local_idx < own_packs:
                        own_in_ofs = (
                            (own_row_begin64 + local_r.to(i64)) * row_packs64 + col64
                        ) * i64(16)
                        own_out_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
                        a0, a1, a2, a3 = gmem_to_rmem(routed_base + own_in_ofs)
                        b0, b1, b2, b3 = gmem_to_rmem(shared_base + own_in_ofs)
                        l0 = add_bf16x2(a0, b0)
                        l1 = add_bf16x2(a1, b1)
                        l2 = add_bf16x2(a2, b2)
                        l3 = add_bf16x2(a3, b3)
                        poll_addr = local_poll_base + own_in_ofs
                        p0, p1, p2, p3 = gmem_to_rmem(poll_addr)
                        while has_zero(p0, p1, p2, p3):
                            p0, p1, p2, p3 = gmem_to_rmem(poll_addr)
                        rmem_to_gmem(
                            out_base + own_out_ofs,
                            add_bf16x2(l0, p0),
                            add_bf16x2(l1, p1),
                            add_bf16x2(l2, p2),
                            add_bf16x2(l3, p3),
                            volatile=False,
                        )
                        rmem_to_gmem(
                            poll_addr, i32(0), i32(0), i32(0), i32(0), volatile=True
                        )

                if own_rows < owner_rows:
                    tail_row64 = own_rows.to(i64)
                    for col_p in cutlass.range(tid, band_cols, stride):
                        tail_ofs = (
                            tail_row64 * row_packs64 + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        rmem_to_gmem(
                            out_base + tail_ofs,
                            i32(0),
                            i32(0),
                            i32(0),
                            i32(0),
                            volatile=False,
                        )

            # Enforce a two-way handshake on T==1 so 2-stage double-buffering never laps.
            if tid == i32(0):
                if peer_rows == i32(0):
                    rmem_to_gmem(
                        peer_write_base,
                        i32(-1),
                        i32(-1),
                        i32(-1),
                        i32(-1),
                        volatile=True,
                    )
                if own_rows == i32(0):
                    h0, h1, h2, h3 = gmem_to_rmem(local_poll_base)
                    while has_zero(h0, h1, h2, h3):
                        h0, h1, h2, h3 = gmem_to_rmem(local_poll_base)
                    rmem_to_gmem(
                        local_poll_base,
                        i32(0),
                        i32(0),
                        i32(0),
                        i32(0),
                        volatile=True,
                    )

    @cute.jit
    def _push_tp4_pack(
        self,
        routed_base,
        shared_base,
        dst_write_base,
        dst_row_begin,
        local_r,
        col64,
        row_packs64,
    ):
        i64 = cutlass.Int64
        in_byte_ofs = ((dst_row_begin + local_r).to(i64) * row_packs64 + col64) * i64(
            16
        )
        ipc_byte_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
        a0, a1, a2, a3 = gmem_to_rmem(routed_base + in_byte_ofs)
        b0, b1, b2, b3 = gmem_to_rmem(shared_base + in_byte_ofs)
        rmem_to_gmem(
            dst_write_base + ipc_byte_ofs,
            encode_zero(add_bf16x2(a0, b0)),
            encode_zero(add_bf16x2(a1, b1)),
            encode_zero(add_bf16x2(a2, b2)),
            encode_zero(add_bf16x2(a3, b3)),
            volatile=True,
        )

    @cute.jit
    def _poll_reduce_tp4_pack(
        self,
        routed_base,
        shared_base,
        out_base,
        self_ipc_stage,
        rank_stride_bytes,
        rank,
        own_row_begin,
        local_r,
        col64,
        row_packs64,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        own_in_ofs = ((own_row_begin + local_r).to(i64) * row_packs64 + col64) * i64(16)
        own_out_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
        l0, l1, l2, l3 = i32(0), i32(0), i32(0), i32(0)
        for src in cutlass.range_constexpr(4):
            x0, x1, x2, x3 = i32(0), i32(0), i32(0), i32(0)
            if rank == i32(src):
                a0, a1, a2, a3 = gmem_to_rmem(routed_base + own_in_ofs)
                b0, b1, b2, b3 = gmem_to_rmem(shared_base + own_in_ofs)
                x0 = add_bf16x2(a0, b0)
                x1 = add_bf16x2(a1, b1)
                x2 = add_bf16x2(a2, b2)
                x3 = add_bf16x2(a3, b3)
            else:
                addr = self_ipc_stage + i64(src) * rank_stride_bytes + own_out_ofs
                x0, x1, x2, x3 = gmem_to_rmem(addr)
                while has_zero(x0, x1, x2, x3):
                    x0, x1, x2, x3 = gmem_to_rmem(addr)
                rmem_to_gmem(addr, i32(0), i32(0), i32(0), i32(0), volatile=True)
            if cutlass.const_expr(src == 0):
                l0, l1, l2, l3 = x0, x1, x2, x3
            else:
                l0 = add_bf16x2(l0, x0)
                l1 = add_bf16x2(l1, x1)
                l2 = add_bf16x2(l2, x2)
                l3 = add_bf16x2(l3, x3)

        rmem_to_gmem(out_base + own_out_ofs, l0, l1, l2, l3, volatile=False)

    @cute.jit
    def _run_one_shot_tp4_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(4))

        own_row_begin = rank * owner_rows
        own_rows = max(i32(0), min(owner_rows, rows - own_row_begin))

        p1 = (rank + i32(1)) & i32(3)
        p2 = (rank + i32(2)) & i32(3)
        p3 = (rank + i32(3)) & i32(3)
        p1_row_begin = p1 * owner_rows
        p2_row_begin = p2 * owner_rows
        p3_row_begin = p3 * owner_rows
        p1_rows = max(i32(0), min(owner_rows, rows - p1_row_begin))
        p2_rows = max(i32(0), min(owner_rows, rows - p2_row_begin))
        p3_rows = max(i32(0), min(owner_rows, rows - p3_row_begin))

        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.num_warps > 1):
            local_warp = cute.arch.warp_idx() & i32(self.num_warps - 1)
            ipc_tid = local_warp * i32(32) + cute.arch.lane_idx()
        else:
            ipc_tid = cute.arch.lane_idx()

        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(4) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)

            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            w_base_1 = peers[p1].to(i64) + rank_slot_ofs
            w_base_2 = peers[p2].to(i64) + rank_slot_ofs
            w_base_3 = peers[p3].to(i64) + rank_slot_ofs
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)

            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)

                p1_packs = p1_rows * band_cols
                p2_packs = p2_rows * band_cols
                p3_packs = p3_rows * band_cols
                own_packs = own_rows * band_cols
                loop_packs = max(max(p1_packs, max(p2_packs, p3_packs)), own_packs)

                for local_idx in cutlass.range(tid, loop_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    col64 = (col_pack_begin + col_p).to(i64)
                    if local_idx < p1_packs:
                        self._push_tp4_pack(
                            routed_base,
                            shared_base,
                            w_base_1,
                            p1_row_begin,
                            local_r,
                            col64,
                            row_packs64,
                        )
                    if local_idx < p2_packs:
                        self._push_tp4_pack(
                            routed_base,
                            shared_base,
                            w_base_2,
                            p2_row_begin,
                            local_r,
                            col64,
                            row_packs64,
                        )
                    if local_idx < p3_packs:
                        self._push_tp4_pack(
                            routed_base,
                            shared_base,
                            w_base_3,
                            p3_row_begin,
                            local_r,
                            col64,
                            row_packs64,
                        )
                    if local_idx < own_packs:
                        self._poll_reduce_tp4_pack(
                            routed_base,
                            shared_base,
                            out_base,
                            self_ipc_stage,
                            rank_stride_bytes,
                            rank,
                            own_row_begin,
                            local_r,
                            col64,
                            row_packs64,
                        )

                pad_rows = owner_rows - own_rows
                if pad_rows > i32(0):
                    pad_packs = pad_rows * band_cols
                    for pad_idx in cutlass.range(tid, pad_packs, stride):
                        pad_r, col_p = self._row_col_in_band(
                            pad_idx, band_cols, full_band
                        )
                        tail_ofs = (
                            (own_rows + pad_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        rmem_to_gmem(
                            out_base + tail_ofs,
                            i32(0),
                            i32(0),
                            i32(0),
                            i32(0),
                            volatile=False,
                        )

            # Enforce 4-rank handshake when any rank owns 0 rows so 2-stage IPC never laps.
            if tid == i32(0):
                if p1_rows == i32(0):
                    rmem_to_gmem(
                        w_base_1, i32(-1), i32(-1), i32(-1), i32(-1), volatile=True
                    )
                if p2_rows == i32(0):
                    rmem_to_gmem(
                        w_base_2, i32(-1), i32(-1), i32(-1), i32(-1), volatile=True
                    )
                if p3_rows == i32(0):
                    rmem_to_gmem(
                        w_base_3, i32(-1), i32(-1), i32(-1), i32(-1), volatile=True
                    )
                if own_rows == i32(0):
                    for src in cutlass.range_constexpr(4):
                        if rank != i32(src):
                            h_addr = self_ipc_stage + i64(src) * rank_stride_bytes
                            h0, h1, h2, h3 = gmem_to_rmem(h_addr)
                            while has_zero(h0, h1, h2, h3):
                                h0, h1, h2, h3 = gmem_to_rmem(h_addr)
                            rmem_to_gmem(
                                h_addr, i32(0), i32(0), i32(0), i32(0), volatile=True
                            )

    @cute.jit
    def _run_hier_unsharded_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_pair,
        w_cross,
        poll_pair,
        poll_cross,
        rank,
        rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        band_packs = rows * band_cols
        for local_idx in cutlass.range(tid, band_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            byte_ofs = (
                local_r.to(i64) * row_packs64 + (col_pack_begin + col_p).to(i64)
            ) * i64(16)
            a0, a1, a2, a3 = gmem_to_rmem(routed_base + byte_ofs)
            b0, b1, b2, b3 = gmem_to_rmem(shared_base + byte_ofs)
            s0, s1 = add_bf16x2(a0, b0), add_bf16x2(a1, b1)
            s2, s3 = add_bf16x2(a2, b2), add_bf16x2(a3, b3)
            rmem_to_gmem(
                w_pair + byte_ofs,
                encode_zero(s0),
                encode_zero(s1),
                encode_zero(s2),
                encode_zero(s3),
                volatile=True,
            )
            pp_addr = poll_pair + byte_ofs
            q0, q1, q2, q3 = gmem_to_rmem(pp_addr)
            while has_zero(q0, q1, q2, q3):
                q0, q1, q2, q3 = gmem_to_rmem(pp_addr)
            rmem_to_gmem(pp_addr, i32(0), i32(0), i32(0), i32(0), volatile=True)

            m0, m1, m2, m3 = i32(0), i32(0), i32(0), i32(0)
            if (rank & i32(1)) == i32(0):
                m0, m1 = add_bf16x2(s0, q0), add_bf16x2(s1, q1)
                m2, m3 = add_bf16x2(s2, q2), add_bf16x2(s3, q3)
            else:
                m0, m1 = add_bf16x2(q0, s0), add_bf16x2(q1, s1)
                m2, m3 = add_bf16x2(q2, s2), add_bf16x2(q3, s3)

            rmem_to_gmem(
                w_cross + byte_ofs,
                encode_zero(m0),
                encode_zero(m1),
                encode_zero(m2),
                encode_zero(m3),
                volatile=True,
            )
            pc_addr = poll_cross + byte_ofs
            c0, c1, c2, c3 = gmem_to_rmem(pc_addr)
            while has_zero(c0, c1, c2, c3):
                c0, c1, c2, c3 = gmem_to_rmem(pc_addr)
            rmem_to_gmem(pc_addr, i32(0), i32(0), i32(0), i32(0), volatile=True)

            t0, t1, t2, t3 = i32(0), i32(0), i32(0), i32(0)
            if rank < i32(2):
                t0, t1 = add_bf16x2(m0, c0), add_bf16x2(m1, c1)
                t2, t3 = add_bf16x2(m2, c2), add_bf16x2(m3, c3)
            else:
                t0, t1 = add_bf16x2(c0, m0), add_bf16x2(c1, m1)
                t2, t3 = add_bf16x2(c2, m2), add_bf16x2(c3, m3)
            rmem_to_gmem(out_base + byte_ofs, t0, t1, t2, t3, volatile=False)

    @cute.jit
    def _run_hier_sharded_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_pair,
        w_cross,
        poll_pair,
        poll_cross,
        rank,
        rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        half_rows = ceil_div(rows, i32(2))
        my_half = rank & i32(1)
        other_half = my_half ^ i32(1)
        my_row_begin = my_half * half_rows
        my_rows = max(i32(0), min(half_rows, rows - my_row_begin))
        other_row_begin = other_half * half_rows
        other_rows = max(i32(0), min(half_rows, rows - other_row_begin))
        my_packs = my_rows * band_cols
        other_packs = other_rows * band_cols
        loop_packs = max(my_packs, other_packs)
        my_row_begin64 = my_row_begin.to(i64)
        other_row_begin64 = other_row_begin.to(i64)

        for local_idx in cutlass.range(tid, loop_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            col64 = (col_pack_begin + col_p).to(i64)

            if local_idx < other_packs:
                other_ofs = (
                    (other_row_begin64 + local_r.to(i64)) * row_packs64 + col64
                ) * i64(16)
                a0, a1, a2, a3 = gmem_to_rmem(routed_base + other_ofs)
                b0, b1, b2, b3 = gmem_to_rmem(shared_base + other_ofs)
                rmem_to_gmem(
                    w_pair + other_ofs,
                    encode_zero(add_bf16x2(a0, b0)),
                    encode_zero(add_bf16x2(a1, b1)),
                    encode_zero(add_bf16x2(a2, b2)),
                    encode_zero(add_bf16x2(a3, b3)),
                    volatile=True,
                )

            if local_idx < my_packs:
                my_ofs = (
                    (my_row_begin64 + local_r.to(i64)) * row_packs64 + col64
                ) * i64(16)
                a0, a1, a2, a3 = gmem_to_rmem(routed_base + my_ofs)
                b0, b1, b2, b3 = gmem_to_rmem(shared_base + my_ofs)
                s0, s1 = add_bf16x2(a0, b0), add_bf16x2(a1, b1)
                s2, s3 = add_bf16x2(a2, b2), add_bf16x2(a3, b3)

                pp_addr = poll_pair + my_ofs
                q0, q1, q2, q3 = gmem_to_rmem(pp_addr)
                while has_zero(q0, q1, q2, q3):
                    q0, q1, q2, q3 = gmem_to_rmem(pp_addr)
                rmem_to_gmem(pp_addr, i32(0), i32(0), i32(0), i32(0), volatile=True)

                m0, m1, m2, m3 = i32(0), i32(0), i32(0), i32(0)
                if my_half == i32(0):
                    m0, m1 = add_bf16x2(s0, q0), add_bf16x2(s1, q1)
                    m2, m3 = add_bf16x2(s2, q2), add_bf16x2(s3, q3)
                else:
                    m0, m1 = add_bf16x2(q0, s0), add_bf16x2(q1, s1)
                    m2, m3 = add_bf16x2(q2, s2), add_bf16x2(q3, s3)

                rmem_to_gmem(
                    w_cross + my_ofs,
                    encode_zero(m0),
                    encode_zero(m1),
                    encode_zero(m2),
                    encode_zero(m3),
                    volatile=True,
                )
                pc_addr = poll_cross + my_ofs
                c0, c1, c2, c3 = gmem_to_rmem(pc_addr)
                while has_zero(c0, c1, c2, c3):
                    c0, c1, c2, c3 = gmem_to_rmem(pc_addr)
                rmem_to_gmem(pc_addr, i32(0), i32(0), i32(0), i32(0), volatile=True)

                t0, t1, t2, t3 = i32(0), i32(0), i32(0), i32(0)
                if rank < i32(2):
                    t0, t1 = add_bf16x2(m0, c0), add_bf16x2(m1, c1)
                    t2, t3 = add_bf16x2(m2, c2), add_bf16x2(m3, c3)
                else:
                    t0, t1 = add_bf16x2(c0, m0), add_bf16x2(c1, m1)
                    t2, t3 = add_bf16x2(c2, m2), add_bf16x2(c3, m3)

                rmem_to_gmem(out_base + my_ofs, t0, t1, t2, t3, volatile=False)
                rmem_to_gmem(
                    w_pair + my_ofs,
                    encode_zero(t0),
                    encode_zero(t1),
                    encode_zero(t2),
                    encode_zero(t3),
                    volatile=True,
                )

            if local_idx < other_packs:
                other_ofs = (
                    (other_row_begin64 + local_r.to(i64)) * row_packs64 + col64
                ) * i64(16)
                ag_addr = poll_pair + other_ofs
                g0, g1, g2, g3 = gmem_to_rmem(ag_addr)
                while has_zero(g0, g1, g2, g3):
                    g0, g1, g2, g3 = gmem_to_rmem(ag_addr)
                rmem_to_gmem(out_base + other_ofs, g0, g1, g2, g3, volatile=False)
                rmem_to_gmem(ag_addr, i32(0), i32(0), i32(0), i32(0), volatile=True)

    @cute.jit
    def _run_hier_tp4_ar(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        band_cap_cols = min(row_packs, i32(self.release_packs))
        use_sharded = (rows >= i32(2)) & (
            (rows * band_cap_cols) > i32(HIER_AR_THRESH_PACKS)
        )

        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.num_warps > 1):
            local_warp = cute.arch.warp_idx() & i32(self.num_warps - 1)
            ipc_tid = local_warp * i32(32) + cute.arch.lane_idx()
        else:
            ipc_tid = cute.arch.lane_idx()

        max_band_packs = (
            ceil_div(rows, i32(2)) if use_sharded else rows
        ) * band_cap_cols
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(4) * rank_stride
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)

            pair_peer = rank ^ i32(1)
            cross_peer = rank ^ i32(2)
            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            w_pair = peers[pair_peer].to(i64) + rank_slot_ofs
            w_cross = peers[cross_peer].to(i64) + rank_slot_ofs

            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            poll_pair = self_ipc_stage + pair_peer.to(i64) * rank_stride * i64(16)
            poll_cross = self_ipc_stage + cross_peer.to(i64) * rank_stride * i64(16)

            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)
                if use_sharded:
                    self._run_hier_sharded_band(
                        routed_base,
                        shared_base,
                        out_base,
                        w_pair,
                        w_cross,
                        poll_pair,
                        poll_cross,
                        rank,
                        rows,
                        col_pack_begin,
                        band_cols,
                        full_band,
                        row_packs64,
                        tid,
                        stride,
                    )
                else:
                    self._run_hier_unsharded_band(
                        routed_base,
                        shared_base,
                        out_base,
                        w_pair,
                        w_cross,
                        poll_pair,
                        poll_cross,
                        rank,
                        rows,
                        col_pack_begin,
                        band_cols,
                        full_band,
                        row_packs64,
                        tid,
                        stride,
                    )

    @cute.jit
    def physical_pack(
        self, virtual, row_base, row_packs, last_band, band_divisor, tail_divisor
    ):
        band, dense = divmod(virtual, band_divisor)
        row, column = cutlass.Int32(0), cutlass.Int32(0)
        if band == last_band:
            row, column = divmod(dense, tail_divisor)
        else:
            row = dense >> self.release_shift
            column = dense & (self.release_packs - 1)
        return (row_base + row) * row_packs + band * self.release_packs + column, band

    @cute.jit
    def push_pack(
        self, routed, shared, peers, stage, rank_stride, rank, index, owner_divisor
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        owner = index // owner_divisor
        target = stage + rank.to(i64) * rank_stride + index.to(i64)
        address = peers[owner].to(i64) + target * i64(16)
        available = cutlass.Boolean(True)
        if cutlass.const_expr(self.check_push_credit):
            if owner != rank:
                a, b, c, d = gmem_to_rmem(address)
                available = (a | b | c | d) == i32(0)
        if available:
            offset = index.to(i64) * i64(16)
            a, b, c, d = gmem_to_rmem(routed.iterator.toint().to(i64) + offset)
            x, y, z, w = gmem_to_rmem(shared.iterator.toint().to(i64) + offset)
            a, b = encode_zero(add_bf16x2(a, x)), encode_zero(add_bf16x2(b, y))
            c, d = encode_zero(add_bf16x2(c, z)), encode_zero(add_bf16x2(d, w))
            rmem_to_gmem(address, a, b, c, d)
        return available

    @cute.jit
    def reduce(self, peers, stage, rank_stride, rank, index, peer, a, b, c, d):
        i32, i64 = cutlass.Int32, cutlass.Int64
        local = peers[rank].to(i64)
        source = stage + index.to(i64)
        blocked = cutlass.Boolean(False)
        for _attempt in cutlass.range_constexpr(self.world_size):
            if peer < i32(self.world_size) and not blocked:
                address = local + (source + peer.to(i64) * rank_stride) * i64(16)
                x, y, z, w = gmem_to_rmem(address)
                if not has_zero(x, y, z, w):
                    if peer == i32(0):
                        a, b, c, d = x, y, z, w
                    else:
                        a, b = add_bf16x2(a, x), add_bf16x2(b, y)
                        c, d = add_bf16x2(c, z), add_bf16x2(d, w)
                    peer += i32(1)
                else:
                    blocked = cutlass.Boolean(True)
        return peer, a, b, c, d, peer == i32(self.world_size)

    @cute.jit
    def clear_input(self, peers, stage, rank_stride, rank, index, source_rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        offset = stage + index.to(i64) + i64(source_rank) * rank_stride
        rmem_to_gmem(
            peers[rank].to(i64) + offset * i64(16), i32(0), i32(0), i32(0), i32(0)
        )

    @cute.jit
    def publish(self, peers, stage, rank_stride, rank, index, destination, a, b, c, d):
        i64 = cutlass.Int64
        target = stage + rank.to(i64) * rank_stride + index.to(i64)
        rmem_to_gmem(peers[destination].to(i64) + target * i64(16), a, b, c, d)

    @cute.jit
    def step_reduce(
        self,
        output,
        peers,
        stage,
        rank_stride,
        rank,
        index,
        owner_base,
        peer,
        a,
        b,
        c,
        d,
    ):
        i64 = cutlass.Int64
        peer, a, b, c, d, done = self.reduce(
            peers, stage, rank_stride, rank, index, peer, a, b, c, d
        )
        if done:
            output_index = index.to(i64)
            if cutlass.const_expr(not self.do_gather):
                output_index -= owner_base
            rmem_to_gmem(
                output.iterator.toint().to(i64) + output_index * i64(16),
                a,
                b,
                c,
                d,
                volatile=False,
            )
            if cutlass.const_expr(self.do_gather):
                a, b, c, d = (
                    encode_zero(a),
                    encode_zero(b),
                    encode_zero(c),
                    encode_zero(d),
                )
            for target_rank in cutlass.range_constexpr(self.world_size):
                self.clear_input(peers, stage, rank_stride, rank, index, target_rank)
                if cutlass.const_expr(self.do_gather):
                    if rank != target_rank:
                        self.publish(
                            peers,
                            stage,
                            rank_stride,
                            rank,
                            index,
                            target_rank,
                            a,
                            b,
                            c,
                            d,
                        )
        return peer, a, b, c, d, done

    @cute.jit
    def try_gather(self, output, peers, stage, rank_stride, rank, index, owner_divisor):
        i32, i64 = cutlass.Int32, cutlass.Int64
        owner = index // owner_divisor
        done = owner == rank
        if owner != rank:
            address = peers[rank].to(i64) + (
                stage + owner.to(i64) * rank_stride + index.to(i64)
            ) * i64(16)
            a, b, c, d = gmem_to_rmem(address)
            if not has_zero(a, b, c, d):
                rmem_to_gmem(
                    output.iterator.toint().to(i64) + index.to(i64) * i64(16),
                    a,
                    b,
                    c,
                    d,
                    volatile=False,
                )
                rmem_to_gmem(address, i32(0), i32(0), i32(0), i32(0))
                done = cutlass.Boolean(True)
        return done

    @cute.jit
    def _run_two_shot(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank, params
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        (
            row_packs,
            num_packs,
            owner_rows,
            owned_packs,
            last_band,
            band_div,
            owned_div,
            tail_div,
            owner_div,
            owner_base,
        ) = params
        lane = cute.arch.lane_idx()
        block = cute.arch.block_idx()[0] * i32(self.num_warps) + (
            cute.arch.warp_idx() & i32(self.num_warps - 1)
        )
        workers = i32(self.grid_x * self.num_warps)
        if block < min(workers, ceil_div(num_packs, i32(32))):
            stride = workers * i32(32)
            if cutlass.const_expr(not self.do_gather):
                for pack in cutlass.range(
                    owned_packs + block * i32(32) + lane, owner_rows * row_packs, stride
                ):
                    rmem_to_gmem(
                        output.iterator.toint().to(i64) + pack.to(i64) * i64(16),
                        i32(0),
                        i32(0),
                        i32(0),
                        i32(0),
                        volatile=False,
                    )
            p, r, g = block * i32(32), block * i32(32), block * i32(32)
            if cutlass.const_expr(not self.do_gather):
                g = num_packs
            pd, rd, gd = (
                p + lane >= num_packs,
                r + lane >= owned_packs,
                g + lane >= num_packs,
            )
            call = epoch[0]
            p_ready, r_ready, peer = i32(-1), i32(-1), i32(0)
            ra, rb, rc, rv = i32(0), i32(0), i32(0), i32(0)
            stage = i64(epoch[3] & i32(1)) * i64(self.world_size) * rank_stride
            while p < num_packs or r < owned_packs or g < num_packs:
                if p < num_packs:
                    if not pd:
                        index, band = self.physical_pack(
                            p + lane, i32(0), row_packs, last_band, band_div, tail_div
                        )
                        if p_ready != band:
                            observed = cute.arch.load(
                                ready.iterator + band, i32, sem="relaxed", scope="gpu"
                            )
                            if observed == call:
                                confirmed = cute.arch.load(
                                    ready.iterator + band,
                                    i32,
                                    sem="acquire",
                                    scope="gpu",
                                )
                                if confirmed == call:
                                    p_ready = band
                        if p_ready == band:
                            pd = self.push_pack(
                                routed,
                                shared,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_div,
                            )
                    if cute.arch.vote_ballot_sync(pd).to(
                        cutlass.Uint32
                    ) == cutlass.Uint32(0xFFFFFFFF):
                        p += stride
                        pd = p + lane >= num_packs
                if r < owned_packs:
                    if not rd:
                        index, band = self.physical_pack(
                            r + lane,
                            rank * owner_rows,
                            row_packs,
                            last_band,
                            owned_div,
                            tail_div,
                        )
                        if r_ready != band:
                            observed = cute.arch.load(
                                ready.iterator + band, i32, sem="relaxed", scope="gpu"
                            )
                            if observed == call:
                                confirmed = cute.arch.load(
                                    ready.iterator + band,
                                    i32,
                                    sem="acquire",
                                    scope="gpu",
                                )
                                if confirmed == call:
                                    r_ready = band
                        if r_ready == band:
                            peer, ra, rb, rc, rv, rd = self.step_reduce(
                                output,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_base,
                                peer,
                                ra,
                                rb,
                                rc,
                                rv,
                            )
                    if cute.arch.vote_ballot_sync(rd).to(
                        cutlass.Uint32
                    ) == cutlass.Uint32(0xFFFFFFFF):
                        r += stride
                        rd = r + lane >= owned_packs
                        peer = i32(0)
                if cutlass.const_expr(self.do_gather):
                    if g < num_packs and g < p:
                        if not gd:
                            index, band = self.physical_pack(
                                g + lane,
                                i32(0),
                                row_packs,
                                last_band,
                                band_div,
                                tail_div,
                            )
                            gd = self.try_gather(
                                output,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_div,
                            )
                        if cute.arch.vote_ballot_sync(gd).to(
                            cutlass.Uint32
                        ) == cutlass.Uint32(0xFFFFFFFF):
                            g += stride
                            gd = g + lane >= num_packs

    @cute.jit
    def __call__(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank, params
    ):
        if cutlass.const_expr(self.one_shot_ar):
            self._run_one_shot_ar(
                routed,
                shared,
                output,
                peers,
                ready,
                epoch,
                rank_stride,
                rank,
                params,
            )
        elif cutlass.const_expr(self.one_shot_rs):
            if cutlass.const_expr(self.world_size == 2):
                self._run_one_shot_rs(
                    routed,
                    shared,
                    output,
                    peers,
                    ready,
                    epoch,
                    rank_stride,
                    rank,
                )
            else:
                self._run_one_shot_tp4_rs(
                    routed,
                    shared,
                    output,
                    peers,
                    ready,
                    epoch,
                    rank_stride,
                    rank,
                )
        elif cutlass.const_expr(self.hier_tp4_ar):
            self._run_hier_tp4_ar(
                routed,
                shared,
                output,
                peers,
                ready,
                epoch,
                rank_stride,
                rank,
            )
        else:
            self._run_two_shot(
                routed,
                shared,
                output,
                peers,
                ready,
                epoch,
                rank_stride,
                rank,
                params,
            )
