"""
NeuroGround — Phase 0 feasibility probe.

Goal (per PLAN §6 Phase 0): confirm the multi-slice / multi-sequence pipeline fits on a
single 24GB RTX 3090 BEFORE committing to training. Builds the real trunk — frozen CLIP
ViT-L/14-336 tower + the local LLaVA-1.5-7B mm_projector + a SliceFormer + late-fusion
front-end — encodes one real BraTS subject (4 sequences x N slices), then runs a full
forward AND backward through the frozen Vicuna-7B decoder with the front-end trainable
(so autograd stores the full-depth activations a real training step would).

The number of visual tokens the fusion emits (`--fusion`) is the dominant memory knob, so
sweep it. Reports peak VRAM per config and a GO / NO-GO verdict against 24GB.

Run:  CUDA_VISIBLE_DEVICES=1 python phase0_feasibility.py
"""
import os, sys, time, argparse, gc, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HARNESS = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/external_llava_train"
MODEL   = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/models/llava-v1.5-7b"
sys.path.insert(0, HARNESS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch, torch.nn as nn
from neuroground.data import build_subject_index, load_subject_slices, SEQUENCES


def gb(x):  # bytes -> GB
    return x / (1024 ** 3)


class SliceFormer(nn.Module):
    """Cross-slice aggregation within a sequence: mean-pool K slices, then refine 576 tokens."""
    def __init__(self, dim=1024, heads=8, layers=2):
        super().__init__()
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)

    def forward(self, x):                 # x: [S, K, T, D]
        x = x.mean(dim=1)                 # -> [S, T, D]  (cross-slice pool)
        return self.tf(x)                 # -> [S, T, D]


class LateFusion(nn.Module):
    """Sequence-identity embeddings + late cross-sequence attention.
    fusion='concat' -> S*T tokens ; fusion='pool' -> T tokens (sequences fused)."""
    def __init__(self, dim=1024, n_seq=4, heads=8, mode="pool"):
        super().__init__()
        self.mode = mode
        self.seq_emb = nn.Parameter(torch.zeros(n_seq, 1, dim))
        nn.init.normal_(self.seq_emb, std=0.02)
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, 2)

    def forward(self, x):                 # x: [S, T, D]
        x = x + self.seq_emb              # add sequence identity
        if self.mode == "concat":
            fused = x.reshape(1, -1, x.shape[-1])          # [1, S*T, D]
        else:                                              # pool: fuse sequences -> T tokens
            fused = x.mean(dim=0, keepdim=True)            # [1, T, D]
        return self.tf(fused)


def build_projector(model):
    """Reuse the real LLaVA mm_projector (1024 -> 4096) for a faithful token count/params."""
    return model.get_model().mm_projector


def run_config(model, tokenizer, vision_tower, imgs, report, n_slices, fusion, device):
    torch.cuda.reset_peak_memory_stats(device)
    dim = 1024
    sliceformer = SliceFormer(dim).to(device).to(torch.float16)
    fuse = LateFusion(dim, n_seq=len(SEQUENCES), mode=fusion).to(device).to(torch.float16)
    projector = build_projector(model)                       # already fp16 on device
    for p in projector.parameters():
        p.requires_grad_(True)                               # make front-end trainable

    S, K = imgs.shape[0], imgs.shape[1]
    flat = imgs.reshape(S * K, *imgs.shape[2:]).to(device).to(torch.float16)  # [S*K,3,H,W]

    with torch.no_grad():
        feats = vision_tower(flat)                           # [S*K, 576, 1024]  (frozen)
    feats = feats.reshape(S, K, feats.shape[1], feats.shape[2])
    feats.requires_grad_(True)

    agg = sliceformer(feats)                                 # [S, 576, 1024]
    fused = fuse(agg)                                        # [1, N_vis, 1024]
    vis_tokens = projector(fused)                            # [1, N_vis, 4096]
    n_vis = vis_tokens.shape[1]

    # report tokens -> embeds ; labels mask the visual span with -100
    ids = tokenizer(report, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
    tok_embeds = model.get_input_embeddings()(ids)           # [1, L, 4096]
    inputs_embeds = torch.cat([vis_tokens, tok_embeds], dim=1)
    labels = torch.cat([torch.full((1, n_vis), -100, device=device, dtype=torch.long), ids], dim=1)

    out = model(inputs_embeds=inputs_embeds, labels=labels, use_cache=False)
    out.loss.backward()

    peak = torch.cuda.max_memory_allocated(device)
    del sliceformer, fuse, feats, agg, fused, vis_tokens, inputs_embeds, out
    gc.collect(); torch.cuda.empty_cache()
    return {"n_slices": n_slices, "fusion": fusion, "n_visual_tokens": int(n_vis),
            "seq_len": int(n_vis + ids.shape[1]), "peak_vram_gb": round(gb(peak), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_slices", type=int, default=3)
    ap.add_argument("--cohort", default="GLI")
    ap.add_argument("--configs", nargs="+", default=["pool", "concat"])
    args = ap.parse_args()
    device = "cuda:0"

    print("[load] building subject index ...")
    idx = build_subject_index()
    subj = next(v for v in idx.values()
                if v.cohort == args.cohort and v.has_all_sequences() and v.seg_path)
    imgs, meta = load_subject_slices(subj, n_slices=args.n_slices)
    report = meta["report_text"] or "Brain MRI report."
    print(f"[data] {subj.subject_id}  imgs={tuple(imgs.shape)}  slices={meta['slice_indices']}")

    print("[load] loading LLaVA-1.5-7B (vision tower + projector + Vicuna-7B) ...")
    t0 = time.time()
    from llava.model.builder import load_pretrained_model
    tokenizer, model, image_processor, _ = load_pretrained_model(
        MODEL, None, "llava-v1.5-7b", device_map=None, device=device)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)                              # freeze the 7B; front-end trains
    vision_tower = model.get_vision_tower()
    if hasattr(vision_tower, "is_loaded") and not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device=device, dtype=torch.float16)      # ensure tower on GPU (fp16)
    print(f"[load] model ready in {time.time()-t0:.0f}s  base VRAM={gb(torch.cuda.memory_allocated(device)):.2f}GB")

    results = []
    for fusion in args.configs:
        try:
            r = run_config(model, tokenizer, vision_tower, imgs, report,
                           args.n_slices, fusion, device)
            r["status"] = "OK"
            print(f"[probe] fusion={fusion:6s} visual_tokens={r['n_visual_tokens']:5d} "
                  f"seq_len={r['seq_len']:5d}  PEAK VRAM={r['peak_vram_gb']:.2f} GB  "
                  f"{'GO ✅' if r['peak_vram_gb'] < 24 else 'NO-GO ❌ (>24GB)'}")
        except torch.cuda.OutOfMemoryError:
            r = {"fusion": fusion, "status": "OOM", "peak_vram_gb": ">24"}
            print(f"[probe] fusion={fusion:6s}  ❌ OOM (exceeds 24GB)")
            torch.cuda.empty_cache()
        results.append(r)

    os.makedirs("results", exist_ok=True)
    json.dump({"subject": subj.subject_id, "n_slices": args.n_slices, "results": results},
              open("results/phase0_feasibility.json", "w"), indent=2)
    print("\n[done] wrote results/phase0_feasibility.json")


if __name__ == "__main__":
    main()
