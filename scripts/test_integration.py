"""Stage 3 integration test — full forward through assembled NeuroGroundCore on a real subject.

Loads the real LLaVA-1.5-7B (vision tower + projector + Vicuna-7B) once, then exercises:
  - fusion=late (pool)   : report_loss finite, 576 visual tokens, burden shapes
  - fusion=early         : report_loss finite, 576 visual tokens
  - PARALLEL burden check: burden-only backward leaves the (grad-enabled) projector's grad None
                           while trunk modules get grads  -> burden path never reaches decoder
  - NoMask (burden off)  : report path intact, burden=None
Run:  CUDA_VISIBLE_DEVICES=1 python scripts/test_integration.py
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HARNESS = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/external_llava_train"
MODEL = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/models/llava-v1.5-7b"
sys.path.insert(0, HARNESS); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from neuroground.data import build_subject_index, load_subject_slices
from neuroground.models.neuroground_core import NeuroGroundCore

DEV = "cuda:0"; DT = torch.float16
ok = True
def check(n, c):
    global ok; ok = ok and c; print(f"  [{'PASS' if c else 'FAIL'}] {n}")

# --- load LLaVA components once ---
from llava.model.builder import load_pretrained_model
tok, model, _, _ = load_pretrained_model(MODEL, None, "llava-v1.5-7b", device_map=None, device=DEV)
model.eval().to(DEV)
for p in model.parameters():
    p.requires_grad_(False)
vt = model.get_vision_tower()
if hasattr(vt, "is_loaded") and not vt.is_loaded:
    vt.load_model()
vt.to(device=DEV, dtype=DT)
projector = model.get_model().mm_projector
print(f"[load] components ready; base VRAM={torch.cuda.memory_allocated(DEV)/1024**3:.1f}GB")

# --- one real subject ---
idx = build_subject_index()
subj = next(v for v in idx.values() if v.cohort == "GLI" and v.has_all_sequences() and v.seg_path)
imgs, meta = load_subject_slices(subj, n_slices=3)
imgs = imgs.unsqueeze(0).to(DEV, DT)                     # [1, S, K, 3, H, W]
ids = tok(meta["report_text"] or "Brain MRI report.", return_tensors="pt",
          truncation=True, max_length=128).input_ids.to(DEV)
print(f"[data] {subj.subject_id} imgs={tuple(imgs.shape)} report_tokens={ids.shape[1]}")

def build(aggregation, fusion, use_burden):
    core = NeuroGroundCore(vt, projector, model, tok, aggregation=aggregation,
                           fusion=fusion, use_burden=use_burden)
    for m in (core.aggregator, getattr(core, "seq_id", None), getattr(core, "late_fusion", None),
              getattr(core, "early_fusion", None), core.burden_head):
        if m is not None:
            m.to(DEV, DT)
    core.clip_mean = core.clip_mean.to(DEV); core.clip_std = core.clip_std.to(DEV)
    return core

def free(*objs):
    for o in objs:
        del o
    import gc; gc.collect(); torch.cuda.empty_cache()

print("\nfusion=late (sliceformer, pool) + burden")
core = build("sliceformer", "late", True)
with torch.no_grad():
    out = core(imgs, ids, labels=ids)
check("report_loss finite", out["report_loss"] is not None and torch.isfinite(out["report_loss"]))
check("576 visual tokens", out["n_visual_tokens"] == 576)
check("burden frac [1,4]", out["burden"]["frac"].shape == (1, 4))
check("burden grade [1,4,G]", out["burden"]["grade_logits"].shape[:2] == (1, 4))
free(out, core)

print("\nfusion=early (Conv2d 4->3, mean_pool) + burden")
core_e = build("mean_pool", "early", True)
with torch.no_grad():
    out_e = core_e(imgs, ids, labels=ids)
check("report_loss finite", out_e["report_loss"] is not None and torch.isfinite(out_e["report_loss"]))
check("576 visual tokens", out_e["n_visual_tokens"] == 576)
free(out_e, core_e)

print("\nPARALLEL burden branch (burden-only backward must NOT reach the projector/decoder)")
core_p = build("sliceformer", "late", True)
for p in projector.parameters():
    p.requires_grad_(True); p.grad = None                # temporarily enable to test structure
core_p.zero_grad()
out_p = core_p(imgs, ids, labels=None)
bl = out_p["burden"]["frac"].sum() + out_p["burden"]["grade_logits"].sum() + out_p["burden"]["lat_logits"].sum()
bl.backward()
proj_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in projector.parameters())
trunk_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in core_p.late_fusion.parameters())
check("projector gets NO grad from burden loss (parallel, not serial)", not proj_grad)
check("trunk (late_fusion) DOES get grad from burden loss", trunk_grad)
for p in projector.parameters():
    p.requires_grad_(False)

free(out_p, core_p)
print("\nNoMask (use_burden=False) — report path intact")
core_n = build("mean_pool", "late", False)
with torch.no_grad():
    out_n = core_n(imgs, ids, labels=ids)
check("report_loss finite", out_n["report_loss"] is not None and torch.isfinite(out_n["report_loss"]))
check("burden is None", out_n["burden"] is None)

print("\n" + ("STAGE 3 INTEGRATION PASSED ✅" if ok else "INTEGRATION FAILED ❌"))
sys.exit(0 if ok else 1)
