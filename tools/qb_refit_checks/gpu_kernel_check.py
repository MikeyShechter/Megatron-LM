"""GPU checks of the QB refit kernels against the existing torch path, and timing of the refit pieces.

One GPU. Usage: python gpu_kernel_check.py <repo> <out.json>
At 1x, 4x and 20x a rank's micro-batch (32768 tokens x 2048 experts, k = 2):
- qb_alpha (kernel) vs (scores - beta).topk(k + 1): alpha bit-equal, indices equal up to ties;
- byte counts of scores - alpha with the row offset vs on the materialized margins (both passes);
- qb_refit_bias (fused) vs finalize's loop (topk, margins, qb_global_beta): bias bit-equal, 1 and 3 steps;
- timings (ms): finalize's loop, qb_refit_bias, and their pieces; peak memory of each;
- the stored-inputs scoring: 20 router GEMMs [32768, 768] x [768, 2048] bf16 -> fp32.
"""
import json
import sys
import time

import torch

sys.path.insert(0, sys.argv[1])
from megatron.core.transformer.moe import moe_utils as U  # noqa: E402
from megatron.core.transformer.moe import qc_kernels  # noqa: E402

dev = torch.device("cuda")
E, K, TOKENS, HIDDEN = 2048, 2, 32768, 768
out = {"kernels": qc_kernels.available(), "rows": {}}
assert out["kernels"], "kernels unavailable"


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - start) / reps * 1000.0


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**30


def finalize_loop(scores, beta0, iterations):
    """_update_router_qb_beta's loop for moe_quantile_bias_iterations > 1 (ema 0, centered)."""
    beta = beta0
    for _ in range(iterations):
        alpha = (scores - beta).topk(K + 1, dim=1).values[:, -1:]
        margins = scores - alpha
        beta = U.qb_global_beta(margins, K, E, None, "exact")
    return beta - beta.mean()


torch.manual_seed(0)
ok = True
for mult in (1, 4, 20):
    rows = TOKENS * mult
    r = {}
    # Scores like a router's logits: per-expert offsets plus token noise.
    scores = torch.randn(rows, E, device=dev) * 1.5 + torch.randn(E, device=dev) * 0.5
    beta = torch.randn(E, device=dev) * 0.3
    beta = beta - beta.mean()

    alpha, idx = qc_kernels.qb_alpha(scores, beta, K + 1, True)
    top = (scores - beta).topk(K + 1, dim=1)
    r["alpha_equal"] = bool(torch.equal(alpha, top.values[:, -1]))
    r["index_rows_differing"] = int((idx != top.indices[:, :-1]).any(dim=1).sum().item())
    del top

    margins = scores - alpha.unsqueeze(1)
    high_off = qc_kernels.bf16_byte_counts(scores, dtype=torch.int32, row_offset=alpha)
    high_mat = qc_kernels.bf16_byte_counts(margins, dtype=torch.int32)
    r["high_counts_equal"] = bool(torch.equal(high_off, high_mat))
    kth = torch.full((E,), rows - rows * K // E, dtype=torch.int64, device=dev)
    raw_high, _ = qc_kernels.select_high_byte(high_mat, kth)
    low_off = qc_kernels.bf16_byte_counts(scores, raw_high, dtype=torch.int32, row_offset=alpha)
    low_mat = qc_kernels.bf16_byte_counts(margins, raw_high, dtype=torch.int32)
    r["low_counts_equal"] = bool(torch.equal(low_off, low_mat))
    del margins

    for iterations in (1, 3):
        ref = finalize_loop(scores, beta, iterations)
        new, start, rms = U.qb_refit_bias(scores, beta, K, None, "exact", iterations)
        r[f"refit_equal_{iterations}"] = bool(torch.equal(new, ref))
        sel = (scores - new).topk(K + 1, dim=1).indices[:, :-1]
        counts = torch.bincount(sel.reshape(-1), minlength=E).double()
        r[f"fit_maxvio_{iterations}"] = (counts.max() / counts.mean() - 1).item()
        del sel
        r[f"ms_finalize_loop_{iterations}"] = timed(lambda: finalize_loop(scores, beta, iterations))
        r[f"ms_refit_{iterations}"] = timed(
            lambda: U.qb_refit_bias(scores, beta, K, None, "exact", iterations)
        )
        r[f"gib_finalize_loop_{iterations}"] = peak(lambda: finalize_loop(scores, beta, iterations))
        r[f"gib_refit_{iterations}"] = peak(
            lambda: U.qb_refit_bias(scores, beta, K, None, "exact", iterations)
        )
    r["ms_torch_topk"] = timed(lambda: (scores - beta).topk(K + 1, dim=1))
    r["ms_qb_alpha"] = timed(lambda: qc_kernels.qb_alpha(scores, beta, K + 1, False))
    r["ms_qb_alpha_indices"] = timed(lambda: qc_kernels.qb_alpha(scores, beta, K + 1, True))
    r["ms_counts_offset"] = timed(
        lambda: qc_kernels.bf16_byte_counts(scores, dtype=torch.int32, row_offset=alpha)
    )
    r["ms_counts_plain"] = timed(lambda: qc_kernels.bf16_byte_counts(scores, dtype=torch.int32))
    r["ms_qb_dual_update_routing"] = timed(lambda: U.qb_dual_update(scores, K, beta, update_beta=False))
    for key in ("alpha_equal", "high_counts_equal", "low_counts_equal", "refit_equal_1", "refit_equal_3"):
        ok &= r[key]
    out["rows"][str(rows)] = r
    print(mult, json.dumps(r), flush=True)
    del scores, alpha, idx

# Stored inputs: scoring 20 kept micro-batches with the router weights.
inputs = torch.randn(20, TOKENS, HIDDEN, device=dev, dtype=torch.bfloat16)
weight = (torch.randn(E, HIDDEN, device=dev) * 0.02).to(torch.bfloat16)
scores = torch.empty(20 * TOKENS, E, device=dev)


def score_all():
    for slot in range(20):
        logits = U.router_gating_linear(inputs[slot], weight, None, torch.float32)
        scores[slot * TOKENS : (slot + 1) * TOKENS].copy_(logits)


with torch.no_grad():
    out["ms_score_20_slots"] = timed(score_all, reps=3)
out["ok"] = bool(ok)
print("ms_score_20_slots", out["ms_score_20_slots"])
print("ALL OK" if ok else "MISMATCH", flush=True)
with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=1)
sys.exit(0 if ok else 1)
