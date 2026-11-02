# NeuroGround — Stage 1 Data Audit

Source inventory: AutoRG-Brain (737 subjects). Master inventory: `data/master_inventory.json`.

## Sequence completeness per cohort

| Cohort | Subjects | Complete (4 seq + seg) | % |
|---|---|---|---|
| GLI | 230 | 230 | 100% |
| MEN | 230 | 230 | 100% |
| MET | 237 | 237 | 100% |
| WMH | 40 | 0 | 0% |

Total complete: **697**. Split (complete only): {'train': 487, 'val': 69, 'test': 141}.

Missing-sequence counts: {'t1n': 40, 't1c': 40, 't2w': 40, 't2f': 40}.

## Laterality validation (affine-aware, LPS-corrected)

Proxy laterality vs. report-stated side over **200** decisive cases: **96% agreement** (192/200). Residual disagreement is expected for bilateral/midline lesions and multi-side reports. **Resolved** — laterality is orientation-correct.

## Burden plausibility spot-check (10 random cases)

| Subject | Cohort | Slices | WT frac | ET frac | Lat (proxy) | Lat (report) |
|---|---|---|---|---|---|---|
| BraTS-MET-00255-000 | MET | [60, 61, 62] | 0.0050 | 0.0005 | right | right |
| BraTS-MET-00167-000 | MET | [86, 87, 88] | 0.0726 | 0.0037 | left | left |
| BraTS-GLI-01083-000 | GLI | [86, 87, 88] | 0.0844 | 0.0117 | right | right |
| BraTS-MEN-01411-000 | MEN | [66, 67, 68] | 0.1359 | 0.0611 | right | — |
| BraTS-MEN-00530-000 | MEN | [124, 125, 126] | 0.0008 | 0.0008 | right | right |
| BraTS-GLI-00012-000 | GLI | [92, 93, 94] | 0.1617 | 0.0001 | left | — |
| BraTS-MET-00021-000 | MET | [35, 36, 37] | 0.0032 | 0.0016 | left | left |
| BraTS-MEN-01116-000 | MEN | [70, 71, 72] | 0.0312 | 0.0067 | right | right |
| BraTS-GLI-01175-000 | GLI | [86, 87, 88] | 0.1400 | 0.0720 | left | — |
| BraTS-MET-00507-000 | MET | [79, 80, 81] | 0.0022 | 0.0008 | right | right |

All WT fractions non-zero and in a plausible range; slice indices are lesion-centered; proxy laterality matches report where the report is decisive.
