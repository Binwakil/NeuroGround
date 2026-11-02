"""NeuroGround evaluation metrics (Stage 4 / PLAN §7).

Report metrics (per-sample averaged, ×100): BLEU-1/4 (NLTK sentence-level, smoothing method 1),
ROUGE-L (F-measure, stemmed), BERTScore-F1 (bert-base-uncased, raw — cached locally).
Burden metrics: WT/TC/ET/edema MAE (parenchyma-normalized fraction) + burden-grade accuracy.

NeuroGround is standalone (PLAN §0); this metric implementation is fixed and internally
consistent — do not cross-compare to LesionSpeak/FedLesionSpeak numbers (different scorers).
"""
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

_SMOOTH = SmoothingFunction().method1
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
SUBREGIONS = ("wt", "tc", "et", "edema")


def report_metrics(preds, refs):
    """preds, refs: list[str]. Returns dict of BLEU-1/4, ROUGE-L, BERTScore-F1 (×100)."""
    b1, b4, rl = [], [], []
    for p, r in zip(preds, refs):
        pt, rt = p.split(), r.split()
        b1.append(sentence_bleu([rt], pt, weights=(1, 0, 0, 0), smoothing_function=_SMOOTH))
        b4.append(sentence_bleu([rt], pt, weights=(.25, .25, .25, .25), smoothing_function=_SMOOTH))
        rl.append(_ROUGE.score(r, p)["rougeL"].fmeasure)
    out = {"BLEU-1": 100 * np.mean(b1), "BLEU-4": 100 * np.mean(b4), "ROUGE-L": 100 * np.mean(rl)}
    try:
        from bert_score import score as bert_score
        _, _, f1 = bert_score(preds, refs, model_type="bert-base-uncased", lang="en",
                              rescale_with_baseline=False, verbose=False)
        out["BERTScore-F1"] = 100 * float(f1.mean())
    except Exception as e:
        out["BERTScore-F1"] = None
        out["_bertscore_error"] = str(e)[:120]
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


def burden_metrics(pred_fracs, tgt_fracs, pred_grades, tgt_grades):
    """pred_fracs/tgt_fracs: [N,4] arrays; pred_grades/tgt_grades: [N,4] int arrays."""
    pf, tf = np.asarray(pred_fracs), np.asarray(tgt_fracs)
    pg, tg = np.asarray(pred_grades), np.asarray(tgt_grades)
    mae = np.abs(pf - tf).mean(axis=0)                       # per subregion
    acc = (pg == tg).mean(axis=0)                            # per subregion
    out = {}
    for i, r in enumerate(SUBREGIONS):
        out[f"MAE_{r}"] = round(float(mae[i]), 4)
        out[f"gradeAcc_{r}"] = round(float(acc[i]), 3)
    out["MAE_mean"] = round(float(mae.mean()), 4)
    out["gradeAcc_mean"] = round(float(acc.mean()), 3)
    return out
