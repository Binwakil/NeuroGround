# Task 2 — TextBraTS acquisition report

**Date:** 2026-07-14. **Status:** acquired and **quarantined** (pending de-duplication).
**Location:** `/data/Projects/llava-tumor-baseline/external_validation/TextBraTS_pending_dedup/`
(deliberately *outside* `AutoRG-Brain/` and `NeuroGround/data/`; full tag in that dir's `STATUS.md`).
**Not merged into the primary training inventory.**

---

## What TextBraTS is

Volume-level text+image dataset for text-guided 3D brain-tumor segmentation (MICCAI 2024;
paper arXiv:2506.16784; license MIT). Built on the **BraTS2020 training set** — **369 glioma
cases**, each with an expert-annotated radiology report + text feature + a prompt template.

## Acquired (290 MB total)

| Item | Source | Path | Contents |
|---|---|---|---|
| Text layer | HF `Jupitern52/TextBraTS` (dataset) | `huggingface_text_layer/TextBraTSData/<id>/` | 369 × `<id>_flair_text.txt` (report) + `<id>_flair_text.npy` (feature) |
| Text/feature/prompt | Google Drive `1i1R6_bVY4VbNtxEIQVsiXUSWuVAtgJhg` | `gdrive_bundle/TextBraTSData/<id>/` + `gdrive_bundle/prompt.txt` | same 369 reports/features **+ prompt template** |

Both text sources carry the same 369 per-subject reports (keyed to `BraTS20_Training_XXX`); the
Drive bundle additionally provides `prompt.txt`. The 135 MB download zip was removed after
extraction. `gdown 6.1.0` was installed into `lesionspeak_clean` for the Drive fetch.

## Underlying images — NOT re-downloaded (already on disk)

TextBraTS ships text only; images must come from BraTS2020. They already exist locally at
`/data/Projects/TwinSegNet_/Data/BraTS2020/TrainingData/` — 369 subjects,
`BraTS20_Training_XXX_{t1,t1ce,t2,flair,seg}.nii`.

**Checked explicitly (per Task-1 carry-forward — not assumed already-handled):**
- All **369 TextBraTS IDs are a subset** of the local BraTS2020 IDs (0 missing).
- **Uniform `.nii`** (369/369) — no `.nii`/`.nii.gz` mixing (contrast: AutoRG's MET cohort mixes both).
- **Uniform orientation LPS, +S/Superior** (sampled 40) — no LPS/RAS mixing here.

⇒ No BraTS2020 registration/download was required; reference the path above (symlink, don't
duplicate ~30 GB, if a local canonical copy is later wanted).

## ⚠️ De-duplication — REQUIRED before any use (flagged for a later step)

TextBraTS is BraTS**2020** glioma; NeuroGround's GLI cohort is RadGenome / BraTS**2021** glioma.
Per the dataset research, **365 of 369 TextBraTS patients overlap (same-patient)** with the
BraTS2021 GLI set — nearly all of TextBraTS is already in the training pool. Using it as
"external validation" without de-duplication would leak training patients.

De-dup procedure (not yet run): (1) BraTS TCGA/IvyGAP/CPTAC crosswalk to identify same-patient
pairs across 2020↔2021; (2) fallback image-hash / volumetric comparison — **feasible because both
image sets are on disk locally**; (3) only the non-overlapping remainder (~4 expected) may be
considered, and that is likely too small to be a useful validation set (a finding in itself).
Until (1)–(2) are done, the directory is quarantined.

## Deviation from the literal task

The task said "acquire the BraTS2020 images (likely free registration)." Registration was
unnecessary — a complete, verified BraTS2020 training set already exists locally, and all 369
TextBraTS-referenced subjects are present in it. Reused rather than re-downloaded.
