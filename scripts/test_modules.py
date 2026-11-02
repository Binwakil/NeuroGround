"""Stage 3 unit tests — shape + gradient-flow checks for the four trainable modules.

CPU, random tensors, fast. Verifies the exit-condition guarantees BEFORE integration:
  - each module produces the expected shapes (all aggregation/fusion options)
  - gradients flow to each module's parameters
  - the burden head is a PARALLEL branch: its loss backprops through the trunk but produces
    NO gradient on the decoder-facing projector (checked at integration), and disabling it
    leaves the report path intact.
Run:  python scripts/test_modules.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from neuroground.models import (SequenceIdentity, SliceAggregator, LateFusion,
                                EarlyFusion, BurdenHead)

B, S, K, T, D, H, W = 2, 4, 3, 576, 1024, 336, 336
ok = True


def check(name, cond):
    global ok
    ok = ok and cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def has_grad(module):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


print("SequenceIdentity")
m = SequenceIdentity(S, D); x = torch.randn(B, S, K, T, D)
y = m(x); check("shape [B,S,K,T,D] preserved", y.shape == (B, S, K, T, D))
y.sum().backward(); check("grad flows to seq embeddings", has_grad(m))

print("SliceAggregator (K -> aggregated)")
for mode in ("mean_pool", "attn_pool", "sliceformer"):
    m = SliceAggregator(D, mode=mode); x = torch.randn(B, S, K, T, D)
    y = m(x); check(f"{mode}: [B,S,K,T,D]->[B,S,T,D]", y.shape == (B, S, T, D))
    if mode != "mean_pool":
        y.sum().backward(); check(f"{mode}: grad flows", has_grad(m))
    # also works with fewer leading dims (early-fusion path: [B,K,T,D]->[B,T,D])
    m2 = SliceAggregator(D, mode=mode); y2 = m2(torch.randn(B, K, T, D))
    check(f"{mode}: [B,K,T,D]->[B,T,D]", y2.shape == (B, T, D))

print("LateFusion")
for out_tokens, exp in (("pool", (B, T, D)), ("concat", (B, S * T, D))):
    m = LateFusion(D, out_tokens=out_tokens); x = torch.randn(B, S, T, D)
    y = m(x); check(f"{out_tokens}: -> {exp}", y.shape == exp)
    y.sum().backward(); check(f"{out_tokens}: grad flows", has_grad(m))

print("EarlyFusion")
m = EarlyFusion(S, out_ch=3); x = torch.randn(B, K, S, H, W)
y = m(x); check("Conv2d(4->3): [B,K,4,H,W]->[B,K,3,H,W]", y.shape == (B, K, 3, H, W))
y.sum().backward(); check("grad flows", has_grad(m))

print("BurdenHead (parallel branch)")
m = BurdenHead(D); fused = torch.randn(B, T, D, requires_grad=True)
out = m(fused)
check("frac shape [B,4] in [0,1]", out["frac"].shape == (B, 4) and out["frac"].min() >= 0 and out["frac"].max() <= 1)
check("grade logits [B,4,G]", out["grade_logits"].shape == (B, 4, m.n_grades))
check("lat logits [B,3]", out["lat_logits"].shape == (B, 3))
(out["frac"].sum() + out["grade_logits"].sum() + out["lat_logits"].sum()).backward()
check("burden loss backprops to fused input (trunk-only path)", fused.grad is not None)
check("grad flows to burden head", has_grad(m))

print("\n" + ("ALL MODULE TESTS PASSED ✅" if ok else "SOME TESTS FAILED ❌"))
sys.exit(0 if ok else 1)
