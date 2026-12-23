# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 PCIe IPC ReduceScatter schedules (TP2 and TP4)."""

import cutlass
import cutlass.cute as cute
from flashinfer.utils import ceil_div

from .ipc_primitives import CuteDslSm120PcieIpcBase, rmem_to_gmem


class CuteDslSm120PcieReduceScatter(CuteDslSm120PcieIpcBase):
    """1xRTT One-Shot PCIe IPC ReduceScatter for SM120 TP2 and TP4."""

    @property
    def cache_key(self):
        return ("reduce_scatter_one_shot", self.world_size)

    @cute.jit
    def _run_one_shot_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        W = self.world_size
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(W))

        own_row_begin = rank * owner_rows
        own_rows = max(i32(0), min(owner_rows, rows - own_row_begin))
        peer_ranks = tuple((rank + i32(k + 1)) & i32(W - 1) for k in range(W - 1))
        peer_row_begins = tuple(p * owner_rows for p in peer_ranks)
        peer_rows = tuple(
            max(i32(0), min(owner_rows, rows - b)) for b in peer_row_begins
        )

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(W) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)

            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            w_bases = tuple(peers[p].to(i64) + rank_slot_ofs for p in peer_ranks)
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)

                peer_packs = tuple(pr * band_cols for pr in peer_rows)
                own_packs = own_rows * band_cols
                loop_packs = own_packs
                for k in cutlass.range_constexpr(W - 1):
                    loop_packs = max(loop_packs, peer_packs[k])

                for local_idx in cutlass.range(tid, loop_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    col64 = (col_pack_begin + col_p).to(i64)
                    ipc_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
                    for k in cutlass.range_constexpr(W - 1):
                        if local_idx < peer_packs[k]:
                            in_ofs = (
                                (peer_row_begins[k] + local_r).to(i64) * row_packs64
                                + col64
                            ) * i64(16)
                            v0, v1, v2, v3 = self._load_local_sum(
                                routed_base, shared_base, in_ofs
                            )
                            self._publish_pack(w_bases[k] + ipc_ofs, v0, v1, v2, v3)
                    if local_idx < own_packs:
                        own_in_ofs = (
                            (own_row_begin + local_r).to(i64) * row_packs64 + col64
                        ) * i64(16)
                        l0, l1, l2, l3 = self._poll_reduce_canonical(
                            routed_base,
                            shared_base,
                            self_ipc_stage,
                            rank_stride_bytes,
                            rank,
                            own_in_ofs,
                            ipc_ofs,
                        )
                        rmem_to_gmem(out_base + ipc_ofs, l0, l1, l2, l3, volatile=False)

                self._zero_pad_rows(
                    out_base,
                    own_rows,
                    owner_rows,
                    col_pack_begin,
                    band_cols,
                    full_band,
                    row_packs64,
                    tid,
                    stride,
                )

            # Enforce W-rank handshake when any rank owns 0 rows so 2-stage IPC never laps.
            if tid == i32(0):
                for k in cutlass.range_constexpr(W - 1):
                    if peer_rows[k] == i32(0):
                        rmem_to_gmem(
                            w_bases[k],
                            i32(-1),
                            i32(-1),
                            i32(-1),
                            i32(-1),
                            volatile=True,
                        )
                if own_rows == i32(0):
                    for src in cutlass.range_constexpr(W):
                        if rank != i32(src):
                            _ = self._poll_and_clear_pack(
                                self_ipc_stage + i64(src) * rank_stride_bytes
                            )

    @cute.jit
    def _run_tp2_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        self._run_one_shot_rs(
            routed, shared, output, peers, ready, epoch, rank_stride, rank
        )

    @cute.jit
    def _run_tp4_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        self._run_one_shot_rs(
            routed, shared, output, peers, ready, epoch, rank_stride, rank
        )

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        if cutlass.const_expr(self.world_size == 2):
            self._run_tp2_rs(
                routed, shared, output, peers, ready, epoch, rank_stride, rank
            )
        else:
            self._run_tp4_rs(
                routed, shared, output, peers, ready, epoch, rank_stride, rank
            )
