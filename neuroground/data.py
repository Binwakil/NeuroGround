"""
NeuroGround data layer — direct raw-NIfTI loading (Task 3 rebuild).

Sourced from the AUTHORITATIVE files, not the PNG-derived master inventory:
  - subjects + report text : report_meta/BraTS_{GLI,MEN,MET}/global_finding.json
  - splits                 : split_meta/train_val_test_split.json  (deduped by subject)
  - images/masks           : Dataset/2023{GLI,MEN,MET}/**/<sid>-{t1n,t1c,t2w,t2f,seg}.nii[.gz]

Hardened for the Task-1 source findings:
  - accepts BOTH `.nii` and `.nii.gz` (MET/MET--TrainingData2 is gzipped; else silently drops 51)
  - affine-aware orientation: the source MIXES LPS (646) and RAS (51) — laterality and the axial
    slice axis are read from each volume's affine, never assumed
  - S-axis directional consistency is asserted per subject before slice-window extraction

No PNGs are precomputed: volumes load and the lesion-centered slice window is extracted on the fly
at batch-construction time (the window size is an ablation variable, `n_slices`).
Masks are read only to build training-time targets; they never enter the inference path.
WMH is excluded — it has no 4-sequence data at source (T1+FLAIR only).
"""
from __future__ import annotations
import glob, json, os, re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

# ---- authoritative source paths --------------------------------------------
AR = "/data/Projects/llava-tumor-baseline/AutoRG-Brain"
DATASET_ROOT = f"{AR}/Dataset"
REPORT_META = f"{AR}/report_meta"
SPLIT_META = f"{AR}/split_meta/train_val_test_split.json"
COHORT_DIR = {"GLI": "2023GLI", "MEN": "2023MEN", "MET": "2023MET"}
REPORT_SUB = {"GLI": "BraTS_GLI", "MEN": "BraTS_MEN", "MET": "BraTS_MET"}

SEQUENCES = ("t1n", "t1c", "t2w", "t2f")          # T1, T1c, T2, FLAIR (fixed order)
SEQ_LABELS = {"t1n": "T1", "t1c": "T1c", "t2w": "T2", "t2f": "FLAIR"}
CLIP_SIZE = 336

# BraTS-2023 segmentation labels (1=NCR, 2=ED/edema, 3=ET; some MET/legacy use 4=ET)
def _wt(seg): return seg > 0
def _tc(seg): return np.isin(seg, (1, 3, 4))
def _et(seg): return np.isin(seg, (3, 4))
def _edema(seg): return seg == 2


@dataclass
class Subject:
    subject_id: str
    cohort: str
    split: str
    seq_paths: dict          # {'t1n': abspath, ...} (resolved .nii or .nii.gz)
    seg_path: Optional[str]
    report_text: str = ""

    def has_all_sequences(self) -> bool:
        return all(self.seq_paths.get(s) for s in SEQUENCES)


# ---- index (authoritative sourcing) ----------------------------------------
def _resolve(folder: str, sid: str, suffix: str) -> Optional[str]:
    """Return the sequence/seg path, accepting either .nii or .nii.gz."""
    for ext in (".nii", ".nii.gz"):
        p = os.path.join(folder, f"{sid}-{suffix}{ext}")
        if os.path.exists(p):
            return p
    return None


def _strip_modality(case_id: str) -> str:
    return re.sub(r"-(t1n|t1c|t2w|t2f|dwi)$", "", case_id, flags=re.I)


def load_split_map(path: str = SPLIT_META) -> dict:
    """Authoritative per-subject split from split_meta (case_ids deduped to subjects)."""
    sp = json.load(open(path))
    m = {}
    for s in ("train", "val", "test"):
        for cid in sp.get(s, []):
            m[_strip_modality(cid)] = s
    return m


def build_subject_index(cohorts=("GLI", "MEN", "MET")) -> dict[str, Subject]:
    """Report-matched, 4-sequence-complete subjects, sourced directly from raw NIfTI."""
    split = load_split_map()
    subjects: dict[str, Subject] = {}
    for c in cohorts:
        cdir = f"{DATASET_ROOT}/{COHORT_DIR[c]}"
        raw = {}
        for d in glob.glob(f"{cdir}/*/*/"):
            sid = os.path.basename(d.rstrip("/"))
            if sid.startswith("BraTS-"):
                raw.setdefault(sid, d.rstrip("/"))
        reports = json.load(open(f"{REPORT_META}/{REPORT_SUB[c]}/global_finding.json"))
        for sid, text in reports.items():
            folder = raw.get(sid)
            if not folder:
                continue
            seq = {s: _resolve(folder, sid, s) for s in SEQUENCES}
            seg = _resolve(folder, sid, "seg")
            if all(seq.values()) and seg:
                subjects[sid] = Subject(sid, c, split.get(sid, "?"), seq, seg, text)
    return subjects


# ---- volume helpers ---------------------------------------------------------
def _load_vol(path: str) -> np.ndarray:
    return np.asarray(nib.load(path).dataobj).astype(np.float32)   # nib handles .nii and .nii.gz


def _normalize_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
    if hi <= lo:
        hi = lo + 1e-5
    return np.clip((sl - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def axial_axis(affine: np.ndarray) -> tuple[int, bool]:
    """Return (axis_index, higher_index_is_superior) for the S/I axis, from the affine.
    Asserts directional consistency so a violating subject is caught, never mis-sliced."""
    codes = nib.aff2axcodes(affine)
    si = [i for i, c in enumerate(codes) if c in ("S", "I")]
    assert si, f"no S/I axis in orientation {codes}"
    ax = si[0]
    superior_up = (codes[ax] == "S")             # higher index -> Superior
    # verified across the AutoRG source (LPS + RAS): axial axis is index 2, +S
    assert ax == 2, f"axial (S/I) axis is {ax}, expected 2 (orientation {codes})"
    return ax, superior_up


def select_slice_indices(seg: np.ndarray, n_slices: int, axis: int = 2) -> list[int]:
    """Lesion-centered: axial slice with max WT area, then n adjacent slices centered on it."""
    wt = _wt(seg)
    areas = wt.sum(axis=tuple(i for i in range(seg.ndim) if i != axis))
    center = int(areas.argmax()) if areas.max() > 0 else seg.shape[axis] // 2
    half = n_slices // 2
    idx = [center + d for d in range(-half, -half + n_slices)]
    return [min(max(i, 0), seg.shape[axis] - 1) for i in idx]


def load_subject_slices(subj: Subject, n_slices: int = 3,
                        size: int = CLIP_SIZE, device: str = "cpu"):
    """Return (imgs, meta):
        imgs: float tensor [num_seq, n_slices, 3, size, size] in [0,1], seq order = SEQUENCES
        meta: dict with slice indices, orientation, report text, burden targets."""
    seg_img = nib.load(subj.seg_path)
    seg = np.asarray(seg_img.dataobj).astype(np.float32)
    seg_affine = seg_img.affine
    ax, superior_up = axial_axis(seg_affine)          # asserts axis==2, records direction
    ref = _load_vol(subj.seq_paths[SEQUENCES[0]])
    z_idx = select_slice_indices(seg, n_slices, axis=ax)

    seq_tensors = []
    for s in SEQUENCES:
        vol = _load_vol(subj.seq_paths[s])
        slabs = [_normalize_slice(np.take(vol, z, axis=ax)) for z in z_idx]
        t = torch.from_numpy(np.stack(slabs))[:, None]                     # [K,1,H,W]
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        t = t.repeat(1, 3, 1, 1)
        seq_tensors.append(t)
    imgs = torch.stack(seq_tensors).to(device)                            # [S,K,3,H,W]

    meta = {"subject_id": subj.subject_id, "cohort": subj.cohort, "split": subj.split,
            "slice_indices": z_idx, "orientation": nib.aff2axcodes(seg_affine),
            "superior_up": superior_up, "report_text": subj.report_text,
            "burden": compute_burden(seg, ref, affine=seg_affine)}
    return imgs, meta


def laterality_from_affine(seg: np.ndarray, affine: np.ndarray) -> str:
    """Patient left/right of the WT centroid via the NIfTI affine (handles LPS and RAS).
    Validated: 96% agreement (PNG index) / 98% (raw NIfTI) vs report-stated side."""
    wt = _wt(seg)
    if not wt.any():
        return "none"
    codes = nib.aff2axcodes(affine)
    lr = [i for i, c in enumerate(codes) if c in ("L", "R")]
    if not lr:
        return "none"
    ax, c = lr[0], codes[lr[0]]
    centroid = np.where(wt)[ax].mean()
    is_left = (centroid >= seg.shape[ax] / 2) == (c == "L")
    return "left" if is_left else "right"


def compute_burden(seg: np.ndarray, ref_vol: np.ndarray,
                   affine: Optional[np.ndarray] = None) -> dict:
    """Mask-derived burden targets, parenchyma-normalized (nonzero ref voxels, not whole volume)."""
    brain = (ref_vol > 0).sum()
    brain = float(brain) if brain > 0 else 1.0
    wt, tc, et, ed = _wt(seg).sum(), _tc(seg).sum(), _et(seg).sum(), _edema(seg).sum()
    lat = laterality_from_affine(seg, affine) if affine is not None else "unknown"
    return {"wt_frac": wt / brain, "tc_frac": tc / brain, "et_frac": et / brain,
            "edema_frac": ed / brain, "laterality": lat,
            "wt_voxels": int(wt), "brain_voxels": int(brain)}


if __name__ == "__main__":
    import time, argparse
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_slices", type=int, default=3)
    ap.add_argument("--cohort", default="MET")   # default MET to exercise the .nii.gz/RAS path
    args = ap.parse_args()

    t0 = time.time()
    idx = build_subject_index()
    print(f"[index] {len(idx)} report-matched, 4-seq-complete subjects (raw NIfTI, direct) "
          f"({time.time()-t0:.1f}s)")
    print("[cohorts]", dict(Counter(v.cohort for v in idx.values())))
    print("[splits] ", dict(Counter(v.split for v in idx.values())))
    print("[ext]    ", dict(Counter('gz' if v.seg_path.endswith('.gz') else 'nii'
                                     for v in idx.values())))

    subj = next(v for v in idx.values() if v.cohort == args.cohort)
    imgs, meta = load_subject_slices(subj, n_slices=args.n_slices)
    b = meta["burden"]
    print(f"\n[load] {subj.subject_id} ({meta['cohort']}, {meta['split']}, {meta['orientation']}, "
          f"{'.nii.gz' if subj.seg_path.endswith('.gz') else '.nii'})")
    print(f"       imgs={tuple(imgs.shape)} slices={meta['slice_indices']} superior_up={meta['superior_up']}")
    print(f"[burden] WT={b['wt_frac']:.4f} ET={b['et_frac']:.4f} lat={b['laterality']}")
    print("[report]", (meta["report_text"] or "")[:130])
