"""CPU test of the router-level refit methods with a stand-in router (no process groups)."""
import sys, types, torch
sys.path.insert(0, sys.argv[1])
from megatron.core.transformer.moe import moe_utils as U
from megatron.core.transformer.moe.router import TopKRouter, QBRefitPassDone

E, K, S, H = 64, 2, 16, 32
torch.manual_seed(0)
cfg = types.SimpleNamespace(moe_quantile_estimator="exact", moe_quantile_bias_iterations=3,
                            moe_router_quantile_balancing_ema=0.0, moe_quantile_histogram_bins=1000,
                            num_moe_experts=E, moe_qb_layerwise_refit=False, moe_qb_stored_inputs=4)
logged = []
weight = torch.randn(E, H) * 0.3

def fake_router():
    r = types.SimpleNamespace()
    r.config, r.topk, r.qb_on_scores, r.init_selection_bias = cfg, K, False, None
    r.qb_beta = torch.zeros(E)
    r.qb_stored_inputs, r.qb_input_store, r.qb_inputs_stored = 4, None, 0
    r.save_bias_update_metrics = lambda old, new: logged.append((old.clone(), new.clone()))
    r.qb_histogram_value_range = lambda beta=None: None
    r.gating = lambda x: x.float() @ weight.t()
    for name in ("_qb_refit_and_select", "_qb_store_input", "qb_refit_from_stored_inputs", "_qb_refits_bias"):
        setattr(r, name, types.MethodType(getattr(TopKRouter, name), r))
    return r

ok = True
# 1. Layer-by-layer pass: 2 own sequences + 6 extra, rows [S, sequences] flattened s-major.
r = fake_router()
r.qb_beta = torch.randn(E) * 0.2
seqs, own = 8, 2
scores = torch.randn(S * seqs, E) * 2
r.qb_refit_pass = {"group": None, "sequences": seqs, "own_sequences": own, "last": False}
old = r.qb_beta.clone()
idx = r._qb_refit_and_select(scores)
new_ref, start_ref, _ = U.qb_refit_bias(scores, old, K, None, "exact", 3)
ok &= torch.equal(r.qb_beta, new_ref)
sel = (scores - new_ref).topk(K + 1, dim=1).indices[:, :-1]
ok &= torch.equal(idx, sel)
c = r.qb_refit_stats["counts"]
own_rows = (torch.arange(S * seqs) % seqs) < own
ok &= torch.equal(c[0], start_ref) and torch.equal(c[1], torch.bincount(sel.reshape(-1), minlength=E))
ok &= torch.equal(c[2], torch.bincount(sel[own_rows].reshape(-1), minlength=E))
print("pass router: bias, routing, start/fit/own counts", ok)
r.qb_refit_pass["last"] = True
try:
    r._qb_refit_and_select(scores); ok = False
except QBRefitPassDone:
    print("last router raises QBRefitPassDone")
# 2. Stored inputs: ring of 4, 6 stores, refit on the 4 kept.
r = fake_router()
inputs = [torch.randn(S, 4, H).to(torch.bfloat16) for _ in range(6)]
for t, x in enumerate(inputs):
    r._qb_store_input(x)
r.qb_beta = torch.randn(E) * 0.2
old = r.qb_beta.clone()
r.qb_refit_from_stored_inputs(None)
kept = inputs[2:]  # the last 4 stores, ring slots 2,3,0,1 hold stores 2,3,4,5
slots = [inputs[4], inputs[5], inputs[2], inputs[3]]  # ring order 0..3
sc = torch.cat([x.reshape(-1, H).float() @ weight.t() for x in slots])
new_ref, start_ref, _ = U.qb_refit_bias(sc, old, K, None, "exact", 3)
ok2 = torch.equal(r.qb_beta, new_ref)
sel = (sc - new_ref).topk(K + 1, dim=1).indices[:, :-1]
per_slot = [torch.bincount(sel[i * S * 4:(i + 1) * S * 4].reshape(-1), minlength=E) for i in range(4)]
c = r.qb_refit_stats["counts"]
ok2 &= torch.equal(c[0], start_ref) and torch.equal(c[1], sum(per_slot))
ok2 &= torch.equal(c[2], per_slot[1]) and torch.equal(c[3], per_slot[2])  # newest = store 5 (slot 1), oldest = store 2 (slot 2)
ok2 &= r.qb_refit_stats["batches"] == 4
print("stored inputs: bias, counts (pool, newest, oldest), kept", ok2)
print("ALL OK" if ok and ok2 else "MISMATCH")
