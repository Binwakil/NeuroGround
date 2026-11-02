# Task 3 — Raw-NIfTI dataloader rebuild + re-validation

**Date:** 2026-07-14. **Status:** DONE. The dataloader now loads raw NIfTI directly (no PNG
intermediate) and is sourced from the authoritative files. Re-validated end-to-end.

## What changed (`neuroground/data.py`)

- **Authoritative sourcing** (replaces the PNG-derived master inventory):
  subjects + report text from `report_meta/BraTS_{GLI,MEN,MET}/global_finding.json`; splits from
  `split_meta/train_val_test_split.json` (deduped by subject); images/masks resolved directly under
  `Dataset/2023{GLI,MEN,MET}/**/`.
- **Both extensions:** `_resolve()` accepts `.nii` *and* `.nii.gz` (else the 51 gzipped MET vanish).
- **Affine-aware, no PNG:** volumes load on the fly; the lesion-centered window (`n_slices`,
  ablation variable) is cut at batch time; per-slice 1–99 pct clip → 336×336. No 8-bit PNG export.
- **Orientation-correct:** `laterality_from_affine()` reads L/R from each affine (LPS + RAS both
  present). New `axial_axis()` derives the S/I axis and its direction from the affine and **asserts**
  it is index 2, +Superior — so any future non-conforming subject is caught, never silently mis-sliced.
- WMH excluded (no 4-sequence data at source).

## Re-validation (against the new loader)

| Check | Result |
|---|---|
| Report-matched, 4-seq-complete subjects | **697** (GLI 230 / MEN 230 / MET 237) |
| Split (authoritative, `split_meta`) | train 487 / val 69 / test 141 |
| File extensions resolved | 646 `.nii` + 51 `.nii.gz` |
| Orientation across all 697 | **476 LPS + 221 RAS, all +S** |
| S-axis directional consistency | ✅ 0 axial-axis assertion failures over all 697 (axis 2, +Superior everywhere) |
| Laterality vs report-stated side (affine-aware) | **96%** (n=200) |
| Load spot-check (`.nii`/`.nii.gz` × LPS/RAS) | all → `[4,3,3,336,336]`, lesion-centered slices, plausible burden, correct laterality |

**Note / correction to Task 1:** orientation is **476 LPS / 221 RAS**, *independent of file
extension* — not "646 LPS / 51 RAS" as an earlier draft stated. The larger RAS share makes the
affine-aware design load-bearing; it passes all 221 RAS.

## Finalized training inventory (for the Stage 4 collator)

**697 GLI/MEN/MET** subjects, consumed via `build_subject_index()` → `load_subject_slices(subj,
n_slices)`. Splits from `split_meta`. WMH excluded. TextBraTS excluded (quarantined, unusable —
Task 2b). This is the loader the Stage 4 collator will build on; no PNG pipeline remains in the path.
