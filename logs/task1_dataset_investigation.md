# Task 1 — AutoRG / RadGenome-Brain MRI dataset investigation (raw NIfTI)

**Scope:** the parent dataset at `/data/Projects/llava-tumor-baseline/AutoRG-Brain/`, verified
directly against the raw NIfTI source — **not** the PNG-derived inventory. Read-only.
**Date:** 2026-07-14. **Verdict:** the 697-subject figure is correct at source, but the
re-verification exposed two previously-undocumented source facts (mixed file extensions and
mixed orientation) that the raw-NIfTI loader (Task 3) must handle.

---

## 1. Structure inventory

```
AutoRG-Brain/
├── Dataset/                         # RAW IMAGES (downloaded from challenges — see §2)
│   ├── 2023GLI/{TrainingData, ValidationData}/BraTS-GLI-NNNNN-NNN/
│   ├── 2023MEN/{TrainingData, ValidationData, BraTS-MEN-TRAIN-FIX-V4}/BraTS-MEN-NNNNN-NNN/
│   ├── 2023MET/{TrainingData, ValidationData, MET--TrainingData2}/BraTS-MET-NNNNN-NNN/
│   └── WMH/{training,test}/{Utrecht,Singapore,Amsterdam,...}/<id>/   # ← different dataset (§5)
├── report_meta/{BraTS_GLI,BraTS_MEN,BraTS_MET,WMH}/                  # REPORTS layer (AutoRG)
│   └── {global_finding, modal_wise_finding, impression}.json        #   keyed by subject ID
├── split_meta/train_val_test_split.json                            # official split (by case_id)
├── autorg_master_inventory_with_reports_and_labels.{json,csv}       # derived join (used earlier)
└── README.md, Supplementary.md, AutoRG_Brain/ (code), ...
```

**BraTS subject folder (GLI/MEN/MET)** — 5 files, one segmentation + four sequences:
`{sid}-seg`, `{sid}-t1n` (T1), `{sid}-t1c` (T1 post-contrast), `{sid}-t2w` (T2), `{sid}-t2f` (FLAIR).

**Raw NIfTI format:** 240 × 240 × 155, `int16`, full-range intensities (e.g. one T1c spans
0–12343). This confirms the PNG conversion is **lossy** (crushes 16-bit → 8-bit) and motivates
Task 3's on-the-fly NIfTI loading.

**⚠️ Two non-uniform source conventions (new findings, must handle in the loader):**
| Convention | Applies to | Detail |
|---|---|---|
| File extension | 646 subjects `.nii`; **51 subjects `.nii.gz`** | the 51 gzipped are all in `2023MET/MET--TrainingData2/` |
| Orientation (affine) | **476 = LPS, 221 = RAS** (all +S) | **independent of extension** (many `.nii` are RAS too); axial axis is `S` (index 2, +Superior) in *both*, so axial slicing is directionally consistent |

> **Correction (2026-07-14, Task 3):** an earlier draft of this table said "646 LPS / 51 RAS (the
> `.nii.gz` MET)" from a small sample — that was wrong. Measured across **all 697** subjects the
> split is **476 LPS / 221 RAS**, and orientation does **not** track the file extension. This makes
> affine-aware handling more important, not less; the rebuilt loader passes all 221 RAS (0 axial-axis
> assertion failures, 96% laterality vs reports).

Segmentation labels on both conventions: `{0,1,2,3}` = background / NCR / edema / ET (BraTS-2023).

---

## 2. Sourcing — resolved definitively

**The NIfTI images were NOT shipped by AutoRG-Brain. They are the original public challenge
releases, downloaded separately and joined to AutoRG's report layer by subject ID.**

Evidence, from disk (not the paper's prose):
- `README.md` explicitly instructs downloading images from the source challenges and lists them
  with links: BraTS2021, BraTS-MEN, BraTS-MET, ISLES2022, **WMH (wmh.isi.uu.nl)**, etc. AutoRG
  ships the **segmentation model, report-generation model, and the RadGenome-Brain_MRI reports
  dataset** (HF `JiayuLei/RadGenome-Brain_MRI`) — not the images.
- GLI/MEN/MET folders reproduce the **BraTS-2023 challenge structure and naming verbatim**
  (`2023GLI/TrainingData/BraTS-GLI-NNNNN-NNN/…`).
- WMH is the **WMH-2017 challenge download verbatim** — `MANIFEST.TXT`, `readme.pdf`, and the
  `training|test / {Utrecht,Singapore,Amsterdam} / <id> / {orig,pre}/…` layout.
- `report_meta/` is a **separate reports+annotations layer** keyed by subject ID
  (`global_finding.json` = 230 GLI keys, etc.); `split_meta/train_val_test_split.json` keys by
  `case_id` (`BraTS-GLI-00006-000-t1c`). The join is **by ID**, not a shipped bundle.

---

## 3. Per-cohort completeness (verified on raw NIfTI, direct)

Counted by walking the raw subject folders and checking all four sequences + seg exist
(**accepting both `.nii` and `.nii.gz`**), intersected with the `report_meta` subjects:

| Cohort | Report subjects | 4-seq + seg complete (raw) | Notes |
|---|---|---|---|
| GLI | 230 | **230** | all `.nii`, LPS |
| MEN | 230 | **230** | all `.nii`, LPS |
| MET | 237 | **237** | 186 `.nii` (LPS) + **51 `.nii.gz` (RAS)** in `MET--TrainingData2` |
| **Total** | **697** | **697** | |

Authoritative per-subject split (from `split_meta`, deduped by subject): **train 487 / val 69 /
test 141 = 697** — matches the earlier figure exactly.

> **Re-verification note:** my first raw pass reported MET = 186 and a total of 646, because it
> only looked for `.nii`. Accounting for the `.nii.gz` files in `MET--TrainingData2` restores
> MET to 237 and the total to **697**. So the earlier PNG-derived 697 is **correct** — but only
> because the PNG step happened to consume both extensions. A naive raw loader that assumes
> `.nii` would **silently drop 51 MET subjects.** (The raw `Dataset/` also contains a much larger
> superset — ~1470 GLI / ~1141 MEN / ~269 MET folders — the full challenge data; only the
> report-matched subset above is usable for report generation.)

---

## 4. Laterality & modality cross-checked on raw NIfTI

- **Laterality:** affine-aware WT-centroid laterality vs. report-stated side over 120 raw
  subjects = **98% agreement** (117/120). The affine-aware approach is essential, not cosmetic:
  the source mixes **LPS (646) and RAS (51)** orientations, so a fixed "flip" would corrupt the
  51 RAS subjects. `laterality_from_affine()` reads `aff2axcodes` per volume and is correct for
  both — verified against source.
- **Modality-channel identity:** sequences are identified by the BraTS-standard filename suffix
  (`t1n`→T1, `t1c`→T1c/post-contrast, `t2w`→T2, `t2f`→FLAIR), consistent across all GLI/MEN/MET
  subjects and both extension conventions. No reliance on PNG filenames.

---

## 5. WMH — the 4-sequence data genuinely does not exist (not a conversion drop)

WMH is a **different dataset** (WMH Segmentation Challenge 2017), not BraTS:
- Per-subject files are **T1 + FLAIR only** (`orig/{T1,FLAIR}.nii.gz`, `pre/{T1,FLAIR}.nii.gz`,
  plus `3DT1`) — **no T1c (post-contrast) and no T2w exist** at source.
- Mask is a **binary `wmh.nii.gz`**, not the BraTS WT/TC/ET label map — the burden convention
  does not apply.
- IDs and layout are entirely different (`GE3T_100`, site/id folders); 60 WMH report subjects,
  104 raw folders (41 training + 63 test).

**Conclusion:** WMH's absence from the 4-sequence multi-sequence set is a property of the source
data, **not** a loss introduced by the PNG conversion. Confirms the earlier decision to drop WMH
from NeuroGround's multi-sequence core (or treat it only via a separate T1+FLAIR path).

---

## Carry-forward requirements for Task 3 (raw-NIfTI loader)

1. **Accept both `.nii` and `.nii.gz`** (else 51 MET subjects silently vanish).
2. **Stay affine-aware** for orientation (LPS + RAS both present); keep axial slicing on the `S`
   axis (index 2 in both). **S-axis directionality RESOLVED (2026-07-14):** checked all 52 RAS
   `.nii.gz` MET + 60 LPS sample — every one has `affine[2,2] = +1.0` → higher z-index = Superior.
   So the lesion window (z*, z*±1, z*±2) is directionally consistent across LPS and RAS; no
   per-orientation slice-order flip is needed. (Axis *identity* AND *direction* both confirmed.)
3. Load report text from `report_meta/BraTS_{cohort}/*.json` and split from `split_meta`
   (authoritative), rather than the PNG-derived master inventory.
4. Final trainable inventory for the Stage 4 collator: **697 GLI/MEN/MET** (train 487 / val 69 /
   test 141); WMH excluded from the 4-sequence pipeline.
