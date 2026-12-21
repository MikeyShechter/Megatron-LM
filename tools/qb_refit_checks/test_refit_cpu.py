"""CPU checks of the QB refit math (PyTorch fallback paths), against finalize's update loop."""
import sys, torch
sys.path.insert(0, sys.argv[1])
from megatron.core.transformer.moe import moe_utils as U

torch.manual_seed(0)
ok = True
for (rows, E, k, iters) in [(4096, 64, 2, 1), (4096, 64, 2, 3), (8192, 256, 8, 3), (2048, 32, 1, 2)]:
    scores = torch.randn(rows, E) * 2 + torch.randn(E) * 0.5
    beta0 = torch.randn(E) * 0.3
    # finalize's loop (iterations > 1 path, which for 1 step equals the margins path)
    beta = beta0
    for _ in range(iters):
        alpha = (scores - beta).topk(k + 1, dim=1).values[:, -1:]
        margins = scores - alpha
        beta = U.qb_global_beta(margins, k, E, None, "exact")
    ref = beta - beta.mean()          # ema 0
    new, start, rms = U.qb_refit_bias(scores, beta0, k, None, "exact", iters)
    same = torch.equal(new, ref)
    # start counts = top-k under beta0
    idx = (scores - beta0).topk(k + 1, dim=1).indices[:, :-1]
    start_ref = torch.bincount(idx.reshape(-1), minlength=E)
    same_start = torch.equal(start, start_ref)
    # row_offset path == materialized path
    a = (scores - beta0).topk(k + 1, dim=1).values[:, -1]
    q1 = U.qb_global_beta(scores, k, E, None, "exact", row_offset=a)
    q2 = U.qb_global_beta(scores - a.unsqueeze(1), k, E, None, "exact")
    same_offset = torch.equal(q1, q2)
    h1 = U.qb_global_beta(scores, k, E, None, "histogram", row_offset=a)
    h2 = U.qb_global_beta(scores - a.unsqueeze(1), k, E, None, "histogram")
    same_hist = torch.equal(h1, h2)
    # ema 0.9
    new9, _, _ = U.qb_refit_bias(scores, beta0, k, None, "exact", iters, ema=0.9)
    ref9 = 0.9 * beta0 + 0.1 * beta; ref9 = ref9 - ref9.mean()
    same_ema = torch.equal(new9, ref9)
    # balance after the refit
    sel = (scores - new).topk(k + 1, dim=1).indices[:, :-1]
    c = torch.bincount(sel.reshape(-1), minlength=E).double()
    mv = (c.max() / c.mean() - 1).item()
    print(rows, E, k, iters, "refit==finalize", same, "start", same_start, "offset", same_offset,
          "hist", same_hist, "ema", same_ema, "rms", [round(x, 5) for x in rms.tolist()], "MaxVio", round(mv, 4))
    ok &= same and same_start and same_offset and same_hist and same_ema
# alpha helper fallback with indices
s = torch.randn(1000, 50); b = torch.randn(50)
al, ix = U.qb_dual_step_alpha(s, b, 3, with_indices=True)
t = (s - b).topk(4, dim=1)
ok &= torch.equal(al, t.values[:, -1]) and torch.equal(ix, t.indices[:, :-1])
print("ALL OK" if ok else "MISMATCH")
