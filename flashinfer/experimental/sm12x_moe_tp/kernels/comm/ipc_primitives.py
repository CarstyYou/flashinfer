# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Low-level SM120 PCIe IPC PTX and pack/band primitives."""

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T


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
    op = "st.volatile.global.v4.b32" if volatile else "st.global.v4.b32"
    llvm.inline_asm(
        None,
        [address.ir_value(), a.ir_value(), b.ir_value(), c.ir_value(), d.ir_value()],
        f"{op} [$0], {{$1, $2, $3, $4}};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_bf16x2(a, b, *, loc=None, ip=None):
    value = llvm.inline_asm(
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
    return cutlass.Int32(value)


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


class CuteDslSm120PcieIpcBase:
    """Shared pack/band wire-protocol primitives for SM120 PCIe IPC collectives."""

    def __init__(self, grid_x, release_columns, world_size=4, *, num_warps=4):
        assert type(world_size) is int and world_size in (2, 4)
        assert num_warps >= 1 and (num_warps & (num_warps - 1)) == 0
        assert release_columns % 8 == 0
        release_packs = release_columns // 8
        assert release_packs > 0 and (release_packs & (release_packs - 1)) == 0
        self.world_size = world_size
        self.grid_x = grid_x
        self.num_warps = num_warps
        self.release_packs = release_packs
        self.release_packs_shift = release_packs.bit_length() - 1
        self.release_packs_mask = release_packs - 1
        self.ipc_threads = num_warps * cute.arch.WARP_SIZE

    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        raise NotImplementedError

    @cute.jit
    def _ipc_tid(self):
        i32 = cutlass.Int32
        local_warp = cute.arch.warp_idx() & i32(self.num_warps - 1)
        return local_warp * i32(32) + cute.arch.lane_idx()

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
        local_r, col_p = i32(0), i32(0)
        if full_band:
            local_r = local_idx >> i32(self.release_packs_shift)
            col_p = local_idx & i32(self.release_packs_mask)
        else:
            local_r = local_idx // band_cols
            col_p = local_idx - local_r * band_cols
        return local_r, col_p

    @cute.jit
    def _add_pack(self, a0, a1, a2, a3, b0, b1, b2, b3):
        return (
            add_bf16x2(a0, b0),
            add_bf16x2(a1, b1),
            add_bf16x2(a2, b2),
            add_bf16x2(a3, b3),
        )

    @cute.jit
    def _load_local_sum(self, routed_base, shared_base, byte_ofs):
        r0, r1, r2, r3 = gmem_to_rmem(routed_base + byte_ofs)
        h0, h1, h2, h3 = gmem_to_rmem(shared_base + byte_ofs)
        return self._add_pack(r0, r1, r2, r3, h0, h1, h2, h3)

    @cute.jit
    def _publish_pack(self, address, v0, v1, v2, v3):
        rmem_to_gmem(
            address,
            encode_zero(v0),
            encode_zero(v1),
            encode_zero(v2),
            encode_zero(v3),
            volatile=True,
        )

    @cute.jit
    def _poll_and_clear_pack(self, address):
        i32 = cutlass.Int32
        p0, p1, p2, p3 = gmem_to_rmem(address)
        while has_zero(p0, p1, p2, p3):
            p0, p1, p2, p3 = gmem_to_rmem(address)
        rmem_to_gmem(address, i32(0), i32(0), i32(0), i32(0), volatile=True)
        return p0, p1, p2, p3

    @cute.jit
    def _zero_pad_rows(
        self,
        out_base,
        own_rows,
        owner_rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        pad_rows = owner_rows - own_rows
        if pad_rows > i32(0):
            pad_packs = pad_rows * band_cols
            for pad_idx in cutlass.range(tid, pad_packs, stride):
                pad_r, pad_c = self._row_col_in_band(pad_idx, band_cols, full_band)
                out_ofs = (
                    (own_rows + pad_r).to(i64) * row_packs64
                    + (col_pack_begin + pad_c).to(i64)
                ) * i64(16)
                rmem_to_gmem(
                    out_base + out_ofs,
                    i32(0),
                    i32(0),
                    i32(0),
                    i32(0),
                    volatile=False,
                )

    @cute.jit
    def _poll_reduce_canonical(
        self,
        routed_base,
        shared_base,
        self_ipc_stage,
        rank_stride_bytes,
        rank,
        local_in_ofs,
        ipc_ofs,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        if cutlass.const_expr(self.world_size == 2):
            # BF16 addition is commutative, so TP2 is bit-exact without branching on rank.
            l0, l1, l2, l3 = self._load_local_sum(
                routed_base, shared_base, local_in_ofs
            )
            peer = rank ^ i32(1)
            p0, p1, p2, p3 = self._poll_and_clear_pack(
                self_ipc_stage + peer.to(i64) * rank_stride_bytes + ipc_ofs
            )
            return self._add_pack(l0, l1, l2, l3, p0, p1, p2, p3)
        l0, l1, l2, l3 = i32(0), i32(0), i32(0), i32(0)
        for src in cutlass.range_constexpr(self.world_size):
            p0, p1, p2, p3 = i32(0), i32(0), i32(0), i32(0)
            if rank == i32(src):
                p0, p1, p2, p3 = self._load_local_sum(
                    routed_base, shared_base, local_in_ofs
                )
            else:
                p0, p1, p2, p3 = self._poll_and_clear_pack(
                    self_ipc_stage + i64(src) * rank_stride_bytes + ipc_ofs
                )
            if cutlass.const_expr(src == 0):
                l0, l1, l2, l3 = p0, p1, p2, p3
            else:
                l0, l1, l2, l3 = self._add_pack(l0, l1, l2, l3, p0, p1, p2, p3)
        return l0, l1, l2, l3
