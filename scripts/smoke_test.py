"""Stage 4 smoke test — peak VRAM WITH the AdamW optimizer instantiated and after real .step()s.

This supersedes Stage 2's forward+backward-only number: it builds the full training path
(LoRA decoder + trainable trunk + burden head), instantiates AdamW (optimizer state = the real
memory cost that a forward+backward probe misses), and runs N genuine optimizer steps on real
subjects, reporting peak VRAM. Reports before ANY full run is launched.

Run:  CUDA_VISIBLE_DEVICES=1 python scripts/smoke_test.py --condition NeuroGroundCore --steps 3 --batch 1
"""
import os, sys, argparse, json, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader
from neuroground.train import build_model, train_step
from neuroground.dataset import NeuroGroundDataset, collate_fn


def gb(x): return x / 1024**3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="NeuroGroundCore")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--n_slices", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    dev = "cuda:0"

    print(f"[build] condition={args.condition} (LoRA decoder + trainable trunk, grad-checkpointing) ...")
    t0 = time.time()
    core, tok, trainable = build_model(args.condition, device=dev)
    n_train = sum(p.numel() for p in trainable)
    print(f"[build] ready in {time.time()-t0:.0f}s | trainable params: {n_train/1e6:.1f}M "
          f"| VRAM after load: {gb(torch.cuda.memory_allocated(dev)):.2f} GB")

    ds = NeuroGroundDataset(tok, split="train", n_slices=args.n_slices)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn, num_workers=2)
    opt = torch.optim.AdamW(trainable, lr=args.lr)     # <-- optimizer state included in the measurement
    print(f"[data] {len(ds)} train subjects | AdamW instantiated over {len(trainable)} tensors")

    core.train()
    torch.cuda.reset_peak_memory_stats(dev)
    it = iter(dl); losses = []
    for step in range(args.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        opt.zero_grad(set_to_none=True)
        loss, parts = train_step(core, batch, dev)
        loss.backward()
        opt.step()                                     # real optimizer step (materializes AdamW m/v)
        losses.append(parts)
        peak = gb(torch.cuda.max_memory_allocated(dev))
        print(f"  step {step+1}/{args.steps}: loss={parts['total']:.3f} "
              f"({', '.join(f'{k}={v:.3f}' for k,v in parts.items() if k!='total')}) "
              f"| peak VRAM so far: {peak:.2f} GB")

    peak = gb(torch.cuda.max_memory_allocated(dev))
    verdict = "GO" if peak < 24 else "NO-GO (>24GB)"
    print(f"\n[RESULT] condition={args.condition} batch={args.batch} n_slices={args.n_slices} "
          f"| trainable={n_train/1e6:.1f}M | PEAK VRAM (AdamW + {args.steps} steps) = {peak:.2f} GB -> {verdict}")
    os.makedirs("results", exist_ok=True)
    json.dump({"condition": args.condition, "batch": args.batch, "n_slices": args.n_slices,
               "trainable_M": round(n_train/1e6, 1), "steps": args.steps,
               "peak_vram_gb_with_optimizer": round(peak, 2), "verdict": verdict,
               "losses": losses}, open("results/stage4_smoke_test.json", "w"), indent=2)
    print("[done] wrote results/stage4_smoke_test.json")


if __name__ == "__main__":
    main()
