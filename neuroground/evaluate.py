"""NeuroGround evaluation loop (Stage 4): generate reports over a split, collect burden
predictions, and compute the full metric suite (report + burden)."""
import numpy as np
import torch

from .metrics import report_metrics, burden_metrics
from .dataset import GRADE_EDGES


def _grades_from_frac(frac):
    return np.digitize(np.asarray(frac), GRADE_EDGES)


@torch.no_grad()
def evaluate(core, dataloader, device, dtype=torch.bfloat16, max_new_tokens=160, limit=None):
    core.eval()
    preds, refs = [], []
    pf, tf, pg, tg = [], [], [], []
    n = 0
    for batch in dataloader:
        imgs = batch["imgs"].to(device, dtype)
        texts, burden = core.generate_report(imgs, max_new_tokens=max_new_tokens)
        preds.extend(texts)
        refs.extend(core.tokenizer.batch_decode(
            [ids[ids != -100] for ids in batch["labels"]], skip_special_tokens=True))
        if burden is not None:
            frac = burden["frac"].float().cpu().numpy()
            pf.extend(frac.tolist())
            pg.extend(_grades_from_frac(frac).tolist())
            tf.extend(batch["burden_frac"].numpy().tolist())
            tg.extend(batch["burden_grade"].numpy().tolist())
        n += len(texts)
        if limit and n >= limit:
            break
    metrics = {"n": n, **report_metrics(preds, refs)}
    if pf:
        metrics.update(burden_metrics(pf, tf, pg, tg))
    return metrics, list(zip(refs, preds))
