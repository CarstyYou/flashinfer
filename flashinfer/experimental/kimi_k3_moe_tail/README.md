# Experimental SM120 Kimi-K3 MoE tail

Owner: Carsty You (@CarstyYou). Upstream tracking issue: pending assignment
before publication. This local integration is not an upstream admission.

The public APIs in `flashinfer.kimi_k3_moe_tail` explicitly opt in and warn
once. There is no automatic backend selection or AOT registration. This
backend supports same-node PCIe TP2/TP4 on SM120, CUDA 13+ and CuTe DSL.
It is independent of the Cake SM100/SM103 and TP12 tail APIs.

Inputs are contiguous, aligned BF16 Routed partials `[T, L]`, Shared partials
`[T, H]`, replicated norm weights `[L]` and dense up weights `[H, L]`.
The output `[T, H]` is replicated after Routed reduction, AddNorm, fused
up-projection plus Shared reduction/Add, and AllGather. TP4 whole mode uses
CE ring with the final BF16 addition in the compute consumers. TP2 and
explicit chunking use direct peers. Ring transport rounds BF16 partials
at each hop, so the association differs from one FP32 sum.

Use the current device of each rank and an explicit initialized TP group:

```python
from flashinfer.kimi_k3_moe_tail import (
    create_kimi_k3_moe_tail_workspace,
    prepare_kimi_k3_moe_tail,
)

workspace = create_kimi_k3_moe_tail_workspace(
    group, tokens, latent_size, hidden_size,
    enable_chunking=True, chunk_tokens=4096,
)
runner = prepare_kimi_k3_moe_tail(
    routed_partial, shared_partial, norm_weight, up_weight, out,
    workspace=workspace,
)
runner()
# After all ordered eager calls and graph replays have completed:
workspace.destroy()
```

Construction, preparation and destruction are collective and outside Graph
capture. Every rank invokes calls in the same order. Use one workspace per
eager stream and serialize its runners and graph replays. Caller tensors keep
their addresses through replay; changing values is supported. A new output
requires its own prepared runner. The Routed event delays only Routed push;
Shared ready is consumed inside UpAdd and does not gate its GEMM mainloop.

`T` and each token chunk must be divisible by TP, including a short final chunk.
`L` must be a multiple of 64 and `H` a multiple of 128. Training/autograd, EP, TP8,
cross-node communication and automatic chunk selection are not supported.

Run `pytest tests/experimental/test_kimi_k3_moe_tail.py` with four SM120
GPUs visible. CPU import checks live in `tests/cpu/test_kimi_k3_moe_tail_api.py`.
The model checkpoint and full serving framework are not part of these tests.

Graduation requires a published tracking issue, finalized lifetime/API
contract, maintained TP2/TP4 CI coverage, reproducible benchmarks and serving
integration. The owner should review these criteria within four weeks of
upstream experimental admission; the feature may otherwise be removed.
