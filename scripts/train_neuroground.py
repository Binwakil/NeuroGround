"""Stage 4 — NeuroGround Phase-1 training run (one condition).

Epoch loop with gradient accumulation, per-epoch val evaluation, and best-val-ROUGE-L
checkpoint selection (program convention). Saves the LoRA adapter + trainable trunk state.
Run per condition, in order: NoMask -> EarlyFusion -> Pooling -> NeuroGroundCore -> (MaskOracle).

2026-07-19 — differential per-group LR (single-variable diagnostic): LoRA decoder adapters keep
the original 2e-4; every freshly-initialized/newly-unfrozen module (projector, sequence-identity,
SliceFormer/aggregator, fusion, burden head) uses a 10x lower rate (default 2e-5) with a short
linear warmup, isolating whether the mode-collapse seen at a shared 2e-4 was an LR-mismatch
artifact for randomly-initialized modules. Nothing else changed: same burden_weight, same batch.

Also saves EVERY epoch's weights now (checkpoints/phase1_<condition>_ep{N}), not just the
best-so-far — losing per-epoch weights blocked a direct collapse-timeline probe last round.

Run:  CUDA_VISIBLE_DEVICES=1 python scripts/train_neuroground.py --condition NoMask --epochs 3
"""
import os, sys, argparse, json, time, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from torch.utils.data import DataLoader
from neuroground.train import build_model, train_step, split_param_groups, make_warmup_scheduler
from neuroground.dataset import NeuroGroundDataset, collate_fn
from neuroground.evaluate import evaluate


def save_ckpt(core, path):
    os.makedirs(path, exist_ok=True)
    core.decoder.save_pretrained(path)                        # LoRA adapter
    # trunk = trainable front-end + the now-trainable projector; exclude decoder (adapter above)
    # and the frozen vision tower (large, unchanged) so checkpoints stay lean.
    trunk = {n: p for n, p in core.state_dict().items()
             if not n.startswith("decoder.") and not n.startswith("vision_tower.")}
    torch.save(trunk, os.path.join(path, "trunk.pt"))         # projector + seq-id/sliceformer/fusion/burden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora_lr", type=float, default=2e-4)
    ap.add_argument("--fresh_lr", type=float, default=2e-5,
                    help="LR for freshly-initialized/newly-unfrozen modules (projector, "
                         "sequence-id, SliceFormer/aggregator, fusion, burden head)")
    ap.add_argument("--warmup_ratio", type=float, default=0.08,
                    help="fraction of total optimizer steps for linear warmup of fresh_lr group")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--n_slices", type=int, default=3)
    ap.add_argument("--burden_weight", type=float, default=0.5)   # unchanged (single-variable test)
    ap.add_argument("--val_limit", type=int, default=None)     # cap val gens for speed if desired
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="RNG seed for fresh-trunk init + train shuffle order. Previously unset "
                         "in every run (each process got whatever seed system entropy gave it) -- "
                         "explicit control added 2026-08-05 to test single-run cosine stability.")
    args = ap.parse_args()
    if args.seed is not None:
        random.seed(args.seed); np.random.seed(args.seed)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = "cuda:0"
    out = args.out or f"checkpoints/phase1_{args.condition}"
    os.makedirs("logs", exist_ok=True); os.makedirs(out, exist_ok=True)
    log = {"condition": args.condition, "args": vars(args), "epochs": []}

    print(f"[build] {args.condition} (seed={args.seed}) ...")
    core, tok, trainable = build_model(args.condition, device=dev)

    groups = split_param_groups(core, lora_lr=args.lora_lr, fresh_lr=args.fresh_lr)
    n_lora = sum(p.numel() for p in groups[0]["params"])
    n_fresh = sum(p.numel() for p in groups[1]["params"])
    opt = torch.optim.AdamW(groups)

    train_ds = NeuroGroundDataset(tok, split="train", n_slices=args.n_slices)
    val_ds = NeuroGroundDataset(tok, split="val", n_slices=args.n_slices)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          collate_fn=collate_fn, num_workers=4)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        collate_fn=collate_fn, num_workers=4)

    steps_per_epoch = len(train_dl) // args.grad_accum + 1   # matches actual opt.step() calls below
    total_steps = steps_per_epoch * args.epochs
    sched, warmup_steps = make_warmup_scheduler(opt, total_steps, args.warmup_ratio)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} | "
          f"lora={n_lora/1e6:.1f}M @ lr={args.lora_lr} | fresh={n_fresh/1e6:.1f}M @ lr={args.fresh_lr} "
          f"(warmup {warmup_steps}/{total_steps} opt-steps = {100*args.warmup_ratio:.0f}%)")

    best_rougeL, best_epoch = -1, -1
    gstep = 0
    for ep in range(1, args.epochs + 1):
        core.train(); t0 = time.time(); run = 0.0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_dl):
            loss, parts = train_step(core, batch, dev, burden_weight=args.burden_weight)
            (loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0:
                opt.step(); sched.step(); gstep += 1
                opt.zero_grad(set_to_none=True)
            run += parts["total"]
            if (i + 1) % 50 == 0:
                fresh_lr_now = opt.param_groups[1]["lr"]
                print(f"  ep{ep} step {i+1}/{len(train_dl)} loss={run/(i+1):.3f} "
                      f"fresh_lr={fresh_lr_now:.2e} ({time.time()-t0:.0f}s)")
        opt.step(); sched.step(); gstep += 1
        opt.zero_grad(set_to_none=True)

        print(f"[eval] ep{ep} generating on val ...")
        vm, _ = evaluate(core, val_dl, dev, limit=args.val_limit)
        vm["train_loss"] = round(run / max(len(train_dl), 1), 4)
        vm["epoch_time_s"] = round(time.time() - t0, 0)
        vm["fresh_lr_at_epoch_end"] = opt.param_groups[1]["lr"]
        log["epochs"].append({"epoch": ep, **vm})
        print(f"[eval] ep{ep}: ROUGE-L={vm['ROUGE-L']} BLEU-1={vm['BLEU-1']} "
              f"BERT-F1={vm.get('BERTScore-F1')} MAE_mean={vm.get('MAE_mean')} "
              f"gradeAcc={vm.get('gradeAcc_mean')}")

        # ALWAYS save per-epoch weights now — losing epoch-1 blocked a direct probe last round.
        ep_path = f"{out}_ep{ep}"
        save_ckpt(core, ep_path)
        print(f"[ckpt] saved epoch {ep} -> {ep_path}")

        if vm["ROUGE-L"] > best_rougeL:
            best_rougeL, best_epoch = vm["ROUGE-L"], ep
            save_ckpt(core, out)                              # best-so-far, at the canonical path
            log["best"] = {"epoch": ep, "val_rougeL": best_rougeL}
            print(f"[ckpt] new best val ROUGE-L={best_rougeL} -> saved {out}")
        json.dump(log, open(f"logs/train_{args.condition}.json", "w"), indent=2)

    print(f"\n[done] {args.condition}: best val ROUGE-L={best_rougeL} @ epoch {best_epoch} | "
          f"ckpt {out} (per-epoch: {out}_ep1..{args.epochs})")


if __name__ == "__main__":
    main()
