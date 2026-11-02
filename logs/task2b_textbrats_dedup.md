# Task 2b — TextBraTS ↔ RadGenome GLI de-duplication (MEASURED)

**Date:** 2026-07-14. **Verdict:** TextBraTS is **not usable as an external glioma validation
set** for NeuroGround — it overlaps almost entirely with the training data, and the confidently
non-overlapping remainder is 0–3 cases. **Keep quarantined.**

## Method

- **Crosswalk (intended primary):** not runnable — no BraTS `name_mapping.csv` / TCGA-IvyGAP-CPTAC
  crosswalk file is present on disk (neither in the local BraTS2020 copy nor on the AutoRG side).
  Fell back to image comparison, as the task permitted.
- **Image fingerprint (used):** the two releases share dims (240×240×155) and LPS orientation but
  have **very different intensity scales** (BraTS2020 t1ce max ≈1.8k vs BraTS2021 t1c max ≈12k), so
  exact hashing fails. Fingerprint = strided load (stride 6) → **z-score of nonzero voxels**
  (intensity-invariant) → L2-normalized vector; match score = cosine. Same-patient pairs land at
  **cos ≈ 1.000**; different patients at **median ≈ 0.28** — cleanly bimodal, so the 0.98 threshold
  is unambiguous. 9 borderline cases were re-checked on a **second modality (FLAIR)**.

## Measured overlap (not the ~4-expected estimate)

| Comparison | Count |
|---|---|
| TextBraTS subjects (BraTS2020 glioma) | 369 |
| In **full BraTS2021-GLI on disk** (cos ≥ 0.98, near-identical) | **360 / 369** |
| — of which in **NeuroGround's 230-subject GLI pool** (direct training-set leakage) | **62** |
| Not matched at strict threshold | 9 |
| — FLAIR re-check: same-patient reprocessed (flair cos 0.71–0.86) | 6 |
| — FLAIR re-check: more distinct, flair cos 0.49–0.58 (still > 0.28 baseline) | 3 |
| **Confidently non-overlapping (external) cases** | **0–3** |

The measured 360/369 corroborates the literature's ~365/369; the 5-case gap is our local
BraTS2021 copy / reprocessing threshold effects, not genuinely novel patients (the FLAIR re-check
shows the "misses" are mostly reprocessed same-patients).

## Consequences

1. **62 of NeuroGround's 230 GLI subjects are TextBraTS patients.** Any use of TextBraTS as
   "validation" would leak 27% of our GLI training pool into the validation set.
2. Even setting leakage aside, the disjoint remainder is **≤ 3 cases and not confidently disjoint**
   — far too small to be a statistically meaningful external glioma validation cohort.

## Recommendation

- **Do NOT use TextBraTS for quantitative external validation.** Document as *acquired-but-unusable
  for validation*; leave quarantined in `external_validation/TextBraTS_pending_dedup/`.
- **Only defensible use** (optional, and subject to PLAN §0 — never cited as validation evidence):
  a **paired report-style comparison**. For the 360 overlapping patients we now hold *two*
  independent human annotations of the same scan (RadGenome's report vs TextBraTS's report), which
  could serve as qualitative/style reference material for the radiologist review (e.g., showing how
  NeuroGround output reads against two annotation styles). This is qualitative only — not a metric.
- The 3 most-distinct cases are too few and too uncertain for anything quantitative.

**Bottom line:** TextBraTS does not extend NeuroGround's evaluation. It stays quarantined; at most
it is a qualitative report-style reference on already-in-pool patients. Do not merge, do not use as
validation.

Artifacts: `logs/dedup_textbrats_vs_glipool.json` (62 pool matches),
`logs/dedup_textbrats_full.json` (360 full-overlap + 9 survivors).

---

## Addendum (2026-07-14) — split partition of the 62 overlaps (report only, no action)

Cross-referenced the 62 TextBraTS-overlapping GLI subjects against `split_meta`:

| Partition | Overlaps | of GLI-230 partition |
|---|---|---|
| test | **13** | 46 |
| val | 7 | 23 |
| train | 42 | 161 |

**13 overlaps already sit in the official test-141** (and 7 in val) — usable for an *optional*
Stage-7 dual-reference evaluation (score generated reports against BOTH RadGenome's and TextBraTS's
report for the same scan) with **no split changes**. Deferred decision; not on the critical path.

test IDs: BraTS-GLI-{00104,00110,00121,00140,00320,00599,01144,01238,01431,01479,01480,01519,01535}-000
val IDs:  BraTS-GLI-{00184,00590,01146,01286,01440,01456,01524}-000
