"""NeuroGround subject-level dataset + collator (Stage 4).

Each item = one subject: multi-slice/multi-sequence images + tokenized report (target) +
burden targets (continuous fraction, ordinal grade, laterality). Built on the raw-NIfTI loader
(`data.py`). Masks are read only to build training-time targets; they never enter the image tensor.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import build_subject_index, load_subject_slices, SEQUENCES

# ordinal burden-grade bin edges on the parenchyma-normalized fraction (PLACEHOLDER —
# the clinical rubric is a later Ghazal item; 4 grades: none/tiny, small, moderate, large)
GRADE_EDGES = (0.005, 0.02, 0.08)
LAT2IDX = {"left": 0, "right": 1, "none": 2, "unknown": 2}
SUBREGIONS = ("wt", "tc", "et", "edema")


def _grade(frac: float) -> int:
    return int(np.digitize(frac, GRADE_EDGES))


class NeuroGroundDataset(Dataset):
    def __init__(self, tokenizer, split="train", cohorts=("GLI", "MEN", "MET"),
                 n_slices=3, max_len=256):
        idx = build_subject_index(cohorts)
        self.subjects = [v for v in idx.values() if split is None or v.split == split]
        self.tok = tokenizer
        self.n_slices = n_slices
        self.max_len = max_len

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, i):
        subj = self.subjects[i]
        imgs, meta = load_subject_slices(subj, n_slices=self.n_slices)   # [S,K,3,H,W]
        b = meta["burden"]
        ids = self.tok(meta["report_text"] or "Brain MRI report.", truncation=True,
                       max_length=self.max_len, return_tensors="pt").input_ids[0]
        frac = torch.tensor([b[f"{r}_frac"] for r in SUBREGIONS], dtype=torch.float32)
        grade = torch.tensor([_grade(b[f"{r}_frac"]) for r in SUBREGIONS], dtype=torch.long)
        lat = torch.tensor(LAT2IDX.get(b["laterality"], 2), dtype=torch.long)
        return {"imgs": imgs, "input_ids": ids, "labels": ids.clone(),
                "burden_frac": frac, "burden_grade": grade, "burden_lat": lat,
                "subject_id": subj.subject_id}


def collate_fn(batch, pad_id=0):
    B = len(batch)
    imgs = torch.stack([b["imgs"] for b in batch])                      # [B,S,K,3,H,W]
    maxlen = max(b["input_ids"].shape[0] for b in batch)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    labels = torch.full((B, maxlen), -100, dtype=torch.long)
    attn = torch.zeros((B, maxlen), dtype=torch.long)
    for j, b in enumerate(batch):
        L = b["input_ids"].shape[0]
        input_ids[j, :L] = b["input_ids"]
        labels[j, :L] = b["labels"]
        attn[j, :L] = 1
    return {"imgs": imgs, "input_ids": input_ids, "labels": labels, "attention_mask": attn,
            "burden_frac": torch.stack([b["burden_frac"] for b in batch]),
            "burden_grade": torch.stack([b["burden_grade"] for b in batch]),
            "burden_lat": torch.stack([b["burden_lat"] for b in batch]),
            "subject_ids": [b["subject_id"] for b in batch]}
