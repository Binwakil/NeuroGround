"""Re-probe visual-token collapse after a training run, at BOTH granularities.

Measures mean pairwise cosine across real subjects for the trained model's visual tokens:
  - token-averaged  (mean over the 576 tokens -> [4096])  — matches the original "0.99" probe
  - full per-token  (flatten [576,4096])                  — matches the later spatial probe
plus a zero-image control, and reads a few generated reports. Reports both numbers so we can
tell whether the projector-unfreeze fix moves both or only the token-averaged one.

Run:  CUDA_VISIBLE_DEVICES=1 python scripts/reprobe_collapse.py --condition NoMask --ckpt checkpoints/phase1_NoMask_trainproj
"""
import os, sys, argparse, itertools
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as Fn
from torch.utils.data import DataLoader
from peft import set_peft_model_state_dict
from neuroground.train import build_model
from neuroground.dataset import NeuroGroundDataset, collate_fn


def meanpair(v):
    cs = [Fn.cosine_similarity(v[i], v[j], dim=0).item() for i, j in itertools.combinations(range(len(v)), 2)]
    return sum(cs) / len(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="NoMask")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    dev = "cuda:0"; DT = torch.bfloat16

    core, tok, _ = build_model(args.condition, device=dev)      # train_projector=True default
    set_peft_model_state_dict(core.decoder, torch.load(f"{args.ckpt}/adapter_model.bin"))
    core.load_state_dict(torch.load(f"{args.ckpt}/trunk.pt"), strict=False)  # incl. trained projector
    core.eval()

    dl = DataLoader(NeuroGroundDataset(tok, split="val", n_slices=3), batch_size=1,
                    shuffle=False, collate_fn=collate_fn)
    subs = [b for i, b in zip(range(args.n), dl)]

    tok_avg, per_tok = [], []
    for b in subs:
        imgs = b["imgs"].to(dev, DT)
        with torch.no_grad():
            vis = core.projector(core.encode_visual(imgs))       # [1,576,4096] TRAINED projector
        tok_avg.append(vis[0].float().mean(0).flatten())         # token-averaged signature
        per_tok.append(vis[0].float().flatten())                 # full per-token signature
    z = torch.zeros_like(subs[0]["imgs"]).to(dev, DT)
    with torch.no_grad():
        vz = core.projector(core.encode_visual(z))[0].float()
    zt, zp = vz.mean(0).flatten(), vz.flatten()

    print(f"=== RE-PROBE after training with TRAINABLE projector ({args.condition}, n={args.n}) ===")
    print(f"  token-averaged  across-subject cosine: {meanpair(tok_avg):.4f}   (frozen-proj baseline ~0.99)")
    print(f"  full per-token  across-subject cosine: {meanpair(per_tok):.4f}   (frozen-proj baseline ~0.88-0.91)")
    print(f"  real0 vs zero  token-averaged: {Fn.cosine_similarity(tok_avg[0],zt,dim=0).item():.4f}"
          f"   per-token: {Fn.cosine_similarity(per_tok[0],zp,dim=0).item():.4f}")

    print("\n=== sample generations (repetition_penalty=1.3) ===")
    for b in subs[:3]:
        texts, _ = core.generate_report(b["imgs"].to(dev, DT), max_new_tokens=140)
        ref = tok.batch_decode([ids[ids != -100] for ids in b["labels"]], skip_special_tokens=True)[0]
        print(f"--- {b['subject_ids'][0]} ---")
        print("REF :", ref[:150])
        print("GEN :", texts[0][:150], "\n")


if __name__ == "__main__":
    main()
