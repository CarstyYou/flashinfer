# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 PCIe IPC collective strategies and host tactic factory."""

import enum

from .all_reduce import (
    TP4_AR_SHARD_THRESH_PACKS,
    CuteDslSm120PcieAllReduceFlat,
    CuteDslSm120PcieAllReduceTp4Hier,
)
from .ipc_primitives import (
    IPC_BAR_ID,
    CuteDslSm120PcieIpcBase,
    add_bf16x2,
    add_completion,
    encode_zero,
    gmem_to_rmem,
    has_zero,
    rmem_to_gmem,
)
from .reduce_scatter import CuteDslSm120PcieReduceScatter


class TpCollective(enum.Enum):
    ALL_REDUCE = enum.auto()
    REDUCE_SCATTER = enum.auto()


def make_pcie_tp_comm(
    grid_x,
    release_columns,
    world_size=4,
    *,
    collective: TpCollective,
    num_warps=4,
    hier_2x2=False,
):
    """Select the concrete PCIe IPC comm strategy (host-side tactic dispatch)."""
    assert type(world_size) is int and world_size in (2, 4)
    assert isinstance(collective, TpCollective)
    if collective is TpCollective.REDUCE_SCATTER:
        return CuteDslSm120PcieReduceScatter(
            grid_x, release_columns, world_size, num_warps=num_warps
        )
    if world_size == 4 and hier_2x2:
        return CuteDslSm120PcieAllReduceTp4Hier(
            grid_x, release_columns, num_warps=num_warps
        )
    return CuteDslSm120PcieAllReduceFlat(
        grid_x, release_columns, world_size, num_warps=num_warps
    )


__all__ = [
    "IPC_BAR_ID",
    "TP4_AR_SHARD_THRESH_PACKS",
    "CuteDslSm120PcieAllReduceFlat",
    "CuteDslSm120PcieAllReduceTp4Hier",
    "CuteDslSm120PcieIpcBase",
    "CuteDslSm120PcieReduceScatter",
    "TpCollective",
    "add_bf16x2",
    "add_completion",
    "encode_zero",
    "gmem_to_rmem",
    "has_zero",
    "make_pcie_tp_comm",
    "rmem_to_gmem",
]
