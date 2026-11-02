"""Self-conditioning prototype (no retrain) — Task per 2026-08-10 instruction.

Runs the burden head first, converts its GRADE predictions (WT/TC/ET/edema extent only --
explicitly excluding laterality, which Task 1 showed carries only marginal signal) into a short
structured text snippet, and prepends that snippet to the prompt before free-text generation.
Tests on the existing Pooling epoch-10 checkpoint (fully collapsed in free text) as a pure
inference-time proof of concept -- no training.

Two questions:
  1. Does conditioning on the model's OWN real burden predictions change the generated text
     at all, vs the unconditioned baseline?
  2. Does varying the FED-BACK text (synthetic minimal vs extensive values, same image) change
     what gets generated, in a way that responds to the text? This is the decisive check: if the
     model reads and reacts to injected extent language at all, that's independent evidence the
     mechanism is worth training properly -- regardless of whether real values happen to help yet.
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader
from peft import set_peft_model_state_dict
from neuroground.train import build_model
from neuroground.dataset import NeuroGroundDataset, collate_fn, SUBREGIONS

CKPT = "checkpoints/phase1_Pooling_lr4e5_10ep_ep10"
TARGET_IDS = {"BraTS-GLI-00012-000", "BraTS-GLI-00184-000", "BraTS-GLI-00187-000",
              "BraTS-GLI-00430-000", "BraTS-GLI-00456-000", "BraTS-GLI-00590-000"}
GRADE_WORD = {0: "minimal/none", 1: "mild", 2: "moderate", 3: "extensive"}
LABEL = {"wt": "whole tumor", "tc": "tumor core", "et": "enhancing tumor", "edema": "edema"}


def grades_to_snippet(grades: dict) -> str:
    """grades: {subregion: int grade 0-3} -> a short structured burden-extent snippet.
    Laterality is deliberately excluded (Task 1: only marginal signal, not reliable to feed back)."""
    parts = [f"{LABEL[r]} extent {GRADE_WORD[g]}" for r, g in grades.items()]
    return "Burden assessment: " + ", ".join(parts) + ". "


def main():
    dev = "cuda:0"; DT = torch.bfloat16
    core, tok, _ = build_model("Pooling", device=dev)
    set_peft_model_state_dict(core.decoder, torch.load(f"{CKPT}/adapter_model.bin"))
    core.load_state_dict(torch.load(f"{CKPT}/trunk.pt"), strict=False)
    core.eval()

    dl = DataLoader(NeuroGroundDataset(tok, split="val", n_slices=3), batch_size=1,
                    shuffle=False, collate_fn=collate_fn)
    subs = [b for b in dl if b["subject_ids"][0] in TARGET_IDS]

    print("=" * 78)
    print("PART 1 — self-conditioning on the model's OWN real burden-grade predictions")
    print("=" * 78)
    for b in subs:
        sid = b["subject_ids"][0]
        imgs = b["imgs"].to(dev, DT)
        with torch.no_grad():
            fused = core.encode_visual(imgs)
            burden = core.burden_head(fused)
        grades = {r: int(burden["grade_logits"][0, i].argmax().item())
                  for i, r in enumerate(SUBREGIONS)}
        snippet = grades_to_snippet(grades)

        base_text, _ = core.generate_report(imgs, max_new_tokens=120)
        cond_text, _ = core.generate_report(imgs, max_new_tokens=120, prompt_text=snippet)
        ref = tok.batch_decode([ids[ids != -100] for ids in b["labels"]], skip_special_tokens=True)[0]

        print(f"\n--- {sid} ---")
        print("REF          :", ref[:150])
        print("burden feed  :", snippet)
        print("BASELINE gen :", base_text[0][:150])
        print("SELF-COND gen:", cond_text[0][:150])
        print("CHANGED?     :", base_text[0][:150] != cond_text[0][:150])

    print("\n" + "=" * 78)
    print("PART 2 — synthetic burden values on the SAME image: does the model react to the text?")
    print("=" * 78)
    probe = subs[0]
    imgs = probe["imgs"].to(dev, DT)
    sid = probe["subject_ids"][0]
    print(f"probe subject: {sid}")

    synth_minimal = grades_to_snippet({r: 0 for r in SUBREGIONS})
    synth_extensive = grades_to_snippet({r: 3 for r in SUBREGIONS})
    base_text, _ = core.generate_report(imgs, max_new_tokens=120)
    min_text, _ = core.generate_report(imgs, max_new_tokens=120, prompt_text=synth_minimal)
    ext_text, _ = core.generate_report(imgs, max_new_tokens=120, prompt_text=synth_extensive)

    print("\nBASELINE (no feed):    ", base_text[0][:170])
    print("\nFED 'minimal' extent:  ", synth_minimal)
    print("  -> generated:         ", min_text[0][:170])
    print("\nFED 'extensive' extent:", synth_extensive)
    print("  -> generated:         ", ext_text[0][:170])
    print("\nminimal vs extensive differ?:", min_text[0][:170] != ext_text[0][:170])
    print("minimal vs baseline differ? :", min_text[0][:170] != base_text[0][:170])
    print("extensive vs baseline differ?:", ext_text[0][:170] != base_text[0][:170])


if __name__ == "__main__":
    main()
