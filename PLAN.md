# NeuroGround: Multi-Slice, Multi-Sequence Vision-Language Grounding for Brain Tumor MRI Report Generation

**Program Plan — Locked Architecture and Contributions**

Author: Almustapha A. Wakili, PhD Student, Department of Computer and Information Sciences, Towson University
Advisors: Dr. Woosub Jung, Dr. Lei Zhang
Radiologist collaborator: Ghazal Ahmadijah
Status: Planning → Phase 0 (feasibility) not yet started
Last updated: July 2026

---

## 0. Standing Rule for This Document

**NeuroGround is written and evaluated as a standalone work.** LesionSpeak and FedLesionSpeak are internal program history — they explain *why* this lab arrived at this design — but neither is peer-reviewed, and **neither is cited as evidence, motivation, or validation in the NeuroGround manuscript.** Every claim in this document that needs support is backed by external, citable literature. Where a claim is grounded only in internal pilot experience, it is explicitly labeled as such and carries no evidentiary weight in the paper.

This rule overrides any earlier draft language in prior planning documents that leaned on LesionSpeak's "modality-expression collapse" finding as justification for a NeuroGround design choice.

---

## 1. Title

**NeuroGround: Multi-Slice, Multi-Sequence Vision-Language Grounding for Brain Tumor MRI Report Generation**

Rationale: "Grounding" in the title ties directly to the paper's headline claim (training-time-only mask-supervised grounding, Contribution 3) rather than a generic "Modeling," which better signals the paper's actual contribution to a reviewer scanning titles.

---

## 2. Motivation (external literature only)

Brain MRI report generation requires reasoning across multiple 2D slices and multiple imaging sequences (T1, T1c, T2, FLAIR) simultaneously — a radiologist rarely reads one slice of one sequence in isolation. Two structural gaps motivate NeuroGround, both supported by external literature rather than internal prior work:

1. **Volumetric fragmentation.** Most medical VLMs either process 3D volumes with expensive native-3D encoders (Med3DVLM, M3D-LaMed, CT2Rep) or decompose volumes into independent 2D slices, losing cross-slice context. Brain3D explicitly identifies this as a "volumetric gap" causing lateralization errors (~15% laterality-inversion rate reported). MS-VLM ("Read Like a Radiologist") demonstrates that a learned cross-slice aggregator over 2D slice features — a "Z-former" — can recover volumetric context without a native 3D encoder, but this has not been applied to brain-tumor-specific, multi-sequence reporting.

2. **Multi-sequence entanglement and mask-dependency.** Segmentation literature is split on whether early channel-concatenation fusion or late attention-based fusion of T1/T1c/T2/FLAIR is superior (NestedFormer, CMAF-Net, and TextBraTS support late/attention fusion; OctopusNet and Hybrid-Fusion Transformer report early fusion as competitive or better). No report-generation VLM has tested this specifically. Separately, every existing mask-conditioned report-generation system (AutoRG-Brain, MAIRA-Seg, PETAR) either requires or strongly prefers segmentation masks to be present **at inference**, which is a barrier to real-world deployment where masks are rarely available outside curated research datasets.

NeuroGround is designed to test both of these as **open, literature-contested hypotheses** — not to assume the more sophisticated mechanism (late fusion, learned aggregation) is automatically superior.

---

## 3. Final Architecture — NeuroGround-Core

The report-generation pathway and the burden-supervision pathway are **structurally separate branches** sharing a common trunk. The burden head does not sit in series with the report decoder; a failure or degradation in burden prediction cannot corrupt report generation.

### 3.1 Shared trunk (report-critical path)

```
T1 / T1c / T2 / FLAIR MRI volumes
        ↓
Lesion-centered slice selection (3–5 slices per sequence; default)
        ↓
Frozen per-slice CLIP ViT-L/14-336 encoding (per sequence, per slice)
        ↓
Sequence-identity embeddings (learned, one per {T1, T1c, T2, FLAIR})
        ↓
SliceFormer — cross-slice aggregation within each sequence
        ↓
Late cross-sequence attention fusion — joint T1/T1c/T2/FLAIR representation
        ↓
        ├──────────────────────────────────────────┐
        ↓ (report path, serial)                     ↓ (burden path, parallel branch)
LLaVA projector                          Burden attribute head
        ↓                                           ↓
Vicuna-7B decoder + LoRA (r=32, α=64)    Continuous + ordinal burden predictions
        ↓                                (WT / TC / ET / edema extent, laterality)
Grounded brain MRI report                          ↓
                                          Structured grounding card
                                          (no advisory / treatment language)
```

### 3.2 Training-time-only mask supervision

During training only, WT/TC/ET segmentation masks are used in two independent ways, both discarded at inference:

- **Text-hint grounding**: masks are converted to structured hints (laterality, lesion class, modality — following the same `[LESION: lat; classes; modality: mod]` convention used elsewhere in the program) and used to supervise report generation.
- **Burden attribute supervision**: masks are converted to continuous burden ratios (per-subregion volume fraction, normalized by a **skull-stripped brain-parenchyma mask**, not by whole-slice pixel count) and discretized into ordinal grades. Both targets supervise the burden attribute head.

At inference, the model receives **MRI sequences only**. No mask, no segmentation model, and no treatment recommendation is required or produced.

### 3.3 Parameter / config summary

| Component | Setting |
|---|---|
| Backbone | LLaVA-v1.5-7B (Vicuna-7B decoder) |
| Vision encoder | CLIP ViT-L/14-336, frozen |
| Adaptation | LoRA, rank r=32, scaling α=64 |
| Multimodal projector | Frozen (inherited from centralized init, consistent with program convention) |
| Slice count (default) | 3–5 lesion-centered slices per sequence |
| Slice count (later ablation only) | 30–60 slices, not the default |
| Sequences | T1, T1c, T2, FLAIR |
| Burden head | Lightweight regression/classification head on fused visual representation; no additional visual pathway |
| Mask use | Training-time only (text hints + burden targets); inference is MRI-only |

---

## 4. Contributions

1. **Slice-aware volumetric architecture without a native 3D encoder.** Lesion-centered multi-slice selection, frozen 2D encoding, and SliceFormer-based cross-slice aggregation, tested directly against average and attention pooling rather than assumed necessary.

2. **Sequence-aware late fusion for multi-contrast MRI.** Explicit sequence-identity embeddings and late cross-sequence attention across T1/T1c/T2/FLAIR, tested directly against early Conv2d(4→3) fusion. The contribution is the controlled comparison itself, not an assumed superiority of late fusion.

3. **Training-time-only mask-supervised grounding.** WT/TC/ET masks act as privileged training supervision and are discarded at inference — the paper's core deployability claim, distinguishing NeuroGround from AutoRG-Brain, MAIRA-Seg, and PETAR, all of which retain masks at inference. A MaskOracle condition (masks available at inference) is reported strictly as an upper-bound reference, never as a deployment target.

4. **Burden-aware clinical grounding via a parallel auxiliary branch.** Mask-derived tumor-burden attributes (whole-tumor, tumor-core, enhancing-tumor, edema extent, laterality), supervised as dual continuous and ordinal targets, predicted at inference by a lightweight attribute head operating on the fused visual representation alone — architecturally parallel to, not serial with, the report decoder. Positioned explicitly against BTReport: NeuroGround tests whether burden supervision can regularize an end-to-end visual pathway while preserving MRI-only inference and free-form generation, rather than replacing visual reasoning with deterministic feature extraction the way BTReport does. The accuracy gap between this head and a MaskOracle-derived burden estimate is reported honestly, not minimized.

5. **Radiologist-adjudicated clinical evaluation.** Structured scoring (laterality, lobe-level localization, enhancement/edema description accuracy, burden consistency, clinically-harmful-error rate) conducted with Ghazal Ahmadijah, benchmarked against AutoRG-Brain, Brain3D, and MS-VLM on a shared RadGenome-Brain MRI split — going beyond automatic-metric-only evaluation.

### Manuscript-ready contribution paragraph

> We propose NeuroGround, a multi-slice, multi-sequence vision-language architecture for grounded brain tumor MRI report generation. NeuroGround encodes lesion-centered slices from T1, T1c, T2, and FLAIR sequences using a frozen 2D visual encoder, aggregates cross-slice information with SliceFormer, and performs late sequence-aware fusion before report decoding. To improve grounding without requiring segmentation masks at inference, NeuroGround uses WT/TC/ET masks as privileged training supervision and derives tumor-burden attributes for auxiliary continuous and ordinal grounding, predicted at inference by a lightweight attribute head operating on MRI-derived features alone. The model is evaluated through automatic report-generation metrics, structured burden-consistency metrics, and radiologist-adjudicated clinical grounding measures.

---

## 5. Datasets

| Dataset | Role | Status |
|---|---|---|
| RadGenome-Brain MRI (AutoRG-Brain) | Primary — report generation, GLI/MEN/MET/WMH cohorts | Confirmed |
| TextBraTS (BraTS2020-derived) | Secondary — subregion-level text-guided segmentation annotations | **Open decision** — see §9 |

**AutoRG-Brain citation**: arXiv:2407.16684 (2024) / published as "Interpretable Brain MRI Report Generation Anchored by Lesion Topography," IEEE JBHI 2025. Do not cite as "IEEE JBHI 2024."

---

## 6. Experiment Plan

### Phase 0 — Feasibility (run first, before any training)

Single cheapest configuration: 3 slices × 4 sequences, frozen CLIP, simple pooling or early fusion, forward pass only. **Goal: confirm the pipeline fits on 2× RTX 3090 (24GB each) before committing to a full training run.** Treat 3D/multi-sequence VRAM feasibility as unvalidated until this pilot completes — do not assume it fits.

### Phase 1 — Core architecture ablation (minimum publishable experiment set)

All five models below share the same training budget, dataset split, and evaluation suite. Burden metrics are logged for all five, not added as a separate phase.

| Model | Tests | Burden metrics |
|---|---|---|
| EarlyFusion — Conv2d(4→3) | Early vs. late fusion | Yes |
| NeuroGround-Core | Headline: SliceFormer + late fusion + burden head | Yes |
| Pooling Variant | Is SliceFormer necessary vs. average/attention pooling | Yes |
| NoMask | Value of training-time mask + burden supervision (floor condition) | Yes |
| MaskOracle | Upper-bound reference — masks available at inference | Yes (reference only) |

**Decision thresholds (pre-registered, not post-hoc):**
- If SliceFormer does not beat pooling by a clinically meaningful margin (e.g., >2 points RadGraph F1 or Laterality F1), simplify to pooling for the reported headline model.
- If early fusion matches or beats late fusion, retain the simpler early-fusion head and reframe the paper's novelty around mask/burden grounding rather than fusion mechanism.
- If the inference-time burden head's MAE approaches NoMask-level (i.e., training-time supervision does not transfer), report this explicitly as a negative result and reposition MaskOracle as the primary burden-accuracy reference rather than claiming inference-time burden prediction as a deployable feature.

### Phase 2 — Oracle and external comparison (only after Phase 1 completes)

| Comparison | Role |
|---|---|
| AutoRG-Brain | Main grounded brain-MRI report-generation baseline |
| Brain3D | Main native-3D brain-tumor VLM baseline (Clinical Pathology F1 0.951 reported) |
| MS-VLM | Slice-aggregation positioning comparison, if architecturally adaptable |
| BTReport | Burden/grounding-mechanism comparator (deterministic extraction vs. NeuroGround's auxiliary-supervision approach) |

---

## 7. Evaluation

### 7.1 Automatic report-generation metrics
BLEU-1/4, ROUGE-L, BERTScore-F1 — consistent with the rest of the program for comparability.

### 7.2 Burden-consistency metrics (new to NeuroGround)
- WT / TC / ET / edema burden MAE (parenchyma-normalized, not whole-slice-normalized — this corrects a stated limitation in the plant-disease severity-estimation literature that inspired this design, where lesion ratio was normalized by whole-image pixels rather than a leaf mask because no leaf mask was available)
- Burden-grade accuracy (ordinal classification)
- **Clinically-harmful-underestimation rate** — cases where the model under-describes large tumor burden, edema, enhancement, or mass effect. **Operational rubric (volume/extent thresholds, what counts as "under-described" in free text) must be defined jointly with Ghazal before this metric is used — do not assume a default threshold.**

### 7.3 Grounding consistency metrics (consistent with program convention)
Laterality accuracy, modality accuracy, lesion-class F1 — following the same keyword-based proxy convention used elsewhere in the program, explicitly flagged as proxy indicators pending radiologist validation.

### 7.4 Radiologist-adjudicated evaluation
Structured scoring rubric (co-designed with Ghazal Ahmadijah): laterality, lobe-level localization, lesion size agreement, edema/enhancement presence, and a binary clinically-harmful-error flag. Target: ≥100 cases stratified across GLI/MEN/MET/WMH.

---

## 8. Baselines

- LLaVA-v1.5 zero-shot
- LLaVA-Med zero-shot
- AutoRG-Brain (external, Phase 2)
- Brain3D (external, Phase 2)
- MS-VLM (external, Phase 2, if adaptable)
- BTReport (external, Phase 2, burden-mechanism comparator)

---

## 9. Open Decisions (explicitly unresolved — do not default)

| Decision | Status | What resolves it |
|---|---|---|
| Does TextBraTS enter NeuroGround's training data? | Open | A scoping pass: does TextBraTS's subregion annotation add anything RadGenome-Brain's own BraTS-derived masks don't already provide? If the answer is "more cases, same annotation type," this is a data-volume decision, deferrable past initial submission. |
| Harmful-underestimation-rate rubric | Open | Joint design session with Ghazal Ahmadijah — thresholds for volume/extent and free-text under-description criteria. |
| MS-VLM adaptability for Phase 2 | Open | Depends on whether MS-VLM's Z-former codebase/checkpoints are accessible and adaptable to brain MRI within the paper's timeline. |

---

## 10. Explicitly Cut From This Version

To prevent scope creep, the following are **not** part of the first NeuroGround paper:

- Treatment or management recommendation output (structured grounding card only — no advisory language)
- Federated learning (belongs to FedLesionSpeak, a separate paper)
- Any claim justified by citing LesionSpeak or FedLesionSpeak as validated evidence
- 30–60 slice window as the default configuration (later ablation only, if Phase 1 succeeds and compute allows)
- Required segmentation masks at inference for the deployable model (MaskOracle is a reference condition only)
- The unproven assumption that late fusion automatically beats early fusion (must be demonstrated in Phase 1, not asserted)

---

## 11. Anticipated Limitations (to state proactively in the manuscript)

- Burden supervision derived from BraTS-convention WT/TC/ET masks may not generalize to non-BraTS-annotated cohorts (e.g., WMH) without adaptation.
- The inference-time burden head is expected to underperform mask-derived (MaskOracle) burden estimates — this gap is a reported finding, not something the paper claims to close.
- Grounding-consistency metrics remain keyword-based proxies pending full radiologist validation of the automatic pipeline.
- Slice-window default (3–5 slices) is chosen for feasibility on 2× RTX 3090, not because it is shown optimal; wider windows are future work contingent on compute.
- Single-institution, single-workstation development (as with the rest of the program) — no genuine multi-site heterogeneity is tested in this paper.

---

## 12. Timeline

Consistent with the broader program's stated caution against over-aggressive scheduling: Phase 0 begins immediately; Phase 1 completion and go/no-go decisions on architecture simplification determine whether Phase 2 (external benchmarking) and radiologist evaluation proceed within the same submission cycle or are deferred to a follow-up. Target venue: IEEE J-BHI (regular submission) or MIDL. Realistic target: Q1 2027, not earlier — an aggressive November 2026 target is explicitly not recommended given Phase 0/1 are not yet started.

---

## ⚠️ RETROACTIVE NOTE (2026-08-04) — early_fusion.conv was never trainable before this date

**Root-cause finding:** `CLIPVisionTower.forward()` in the vendored LLaVA harness carries its own
`@torch.no_grad()` decorator, independent of any `no_grad` usage at the call site. For the
early-fusion path (NoMask, EarlyFusion), `early_fusion.conv` sits *before* the CLIP call with
nothing else trainable in between — so this decorator silently severed the entire gradient path
back to it. Confirmed via `fused.requires_grad == False` and `early_fusion.conv.weight.grad is
None` after real `backward()` calls from **both** report_loss and burden_loss, in every run to
date. Fixed by bypassing the decorated wrapper (`NeuroGroundCore._clip_grad`, calling the raw
undecorated `CLIPVisionModel` + `feature_select` directly) plus CLIP-level gradient checkpointing
(needed because backward through CLIP's ~24 layers, never previously required, pushed VRAM to
22.35/23.3GB — a `CUDNN_STATUS_NOT_INITIALIZED` was this OOM surfacing as a misleading cuDNN error,
not a real cuDNN fault). Late fusion (Pooling/Core) was never affected — `sequence_identity`'s
learnable embedding sits *after* the no_grad CLIP call in that path, re-establishing a genuine
gradient connection on its own.

**Do not cite `early_fusion.conv`'s exact 0.000000% weight movement from any prior run (NoMask
2e-5, NoMask 8e-5, EarlyFusion 8e-5) as evidence of "fast convergence."** It was never connected to
either loss — the parameter was frozen by omission, not by training reaching a optimum. Every
generation/collapse result gathered on NoMask/EarlyFusion during that window is uninterpretable as
evidence about *learning dynamics specifically involving early_fusion.conv* (the projector and
burden_head, which each have their own weights independent of `fused`'s grad status, *did* learn
as reported). Re-running NoMask/EarlyFusion with the fix, if ever prioritized again, is required
before drawing further conclusions from them.

## Implementation status (living section — internal, not for manuscript)

- **2026-07-12** — Project scaffolded under `Brain-VLMs/NeuroGround/`. Environment verified: `lesionspeak_clean` conda env, torch 2.1.2+cu121, transformers 4.37.2, peft 0.6.2, nibabel 5.4.2; 2× RTX 3090 (24GB) both free. Multi-sequence source data confirmed on disk at `/data/Projects/llava-tumor-baseline/AutoRG-Brain/Dataset/` (BraTS 2023 GLI/MEN/MET + WMH; per subject: `-t1n/-t1c/-t2w/-t2f/-seg.nii`), indexed by `AutoRG-Brain/autorg_master_inventory_with_reports_and_labels.json` (2,828 per-(subject,sequence) entries with split/cohort/report).
- **Data layer** (`neuroground/data.py`): subject index groups the inventory into **697 subjects with all 4 sequences + seg** (GLI 230 / MEN 230 / MET 237; splits train 487 / val 69 / test 141). Loader does lesion-centered slice selection, per-slice 1–99 pct intensity clip → 336×336 3-channel, output `[n_seq, n_slices, 3, 336, 336]`, plus mask-derived burden (WT/TC/ET/edema fractions parenchyma-normalized, + laterality). Self-test passes.
- **⚠️ Data caveat found:** the burden **laterality proxy** (WT-centroid vs. mid-x) disagreed with a report's stated side on the first GLI subject (proxy "left" vs. report "right parietal") — a BraTS voxel-orientation issue (radiological vs. array x-direction). Laterality mapping must be validated/flipped against report text or NIfTI affine before it is used as a burden target. Tracked as an open item.
- **Phase 0 feasibility — GO ✅ (2026-07-12)** (`phase0_feasibility.py` → `results/phase0_feasibility.json`): real trunk (frozen CLIP ViT-L/14-336 + LLaVA-1.5-7B mm_projector + SliceFormer + late fusion) with full forward **and backward** through the frozen Vicuna-7B on one subject, single RTX 3090. Base model 13.22 GB. **`pool` fusion (3 slices × 4 seq → 576 visual tokens, seq_len 619): peak 16.99 GB — fits with ~7 GB headroom.** `concat` fusion (4×576 = 2304 tokens) **OOMs >24 GB** under eager attention + no gradient checkpointing. **Implication:** the default deployable config (pool → 576 tokens) is comfortably trainable; a concat/all-token variant is only feasible with gradient checkpointing and/or flash-attention — treat as a memory-gated ablation, not the default.

### Staged execution plan — progress (gated)

- **Stage 0 (env/repo) — DONE.** Dirs `neuroground/{models}`, `scripts/ configs/ logs/ checkpoints/ eval/ data/ results/`; `configs/base_config.yaml` (locked params); env = `lesionspeak_clean`. Exit condition (trivial CLIP+7B forward) satisfied by the Phase 0 probe.
- **Stage 1 (data audit + preprocessing) — DONE.** `neuroground/data.py` (index + multi-slice loader + burden), `scripts/build_inventory.py` → `data/master_inventory.json` (737 subjects) + `logs/data_audit.md`. **Completeness: GLI 230 / MEN 230 / MET 237 = 100% complete (4 seq + seg); WMH 0/40 complete.** Splits (complete): train 487 / val 69 / test 141. **⚠️ WMH FINDING: no WMH subject has the 4-sequence BraTS layout — WMH cannot enter multi-sequence training/eval as-is; the "stratified across GLI/MEN/MET/WMH" radiologist-eval target (§7.4) and cohort list (§5) need WMH either dropped or handled via a separate single-sequence path. Decision needed.** **Laterality bug RESOLVED:** affine-aware (BraTS is LPS) laterality validated at **96% agreement** vs report-stated side (192/200); 10-case burden spot-check all plausible + lesion-centered. Exit condition met.
- **Stage 2 (Phase 0 feasibility GATE) — PASSED** (see above): GO on single RTX 3090 at pool/576-token config.
- **Stage 3 (core modules) — DONE (2026-07-14).** `neuroground/models/{sequence_identity, sliceformer, late_fusion, early_fusion, burden_head, neuroground_core}.py`. Swappable axes wired: `SliceAggregator(mode={sliceformer,mean_pool,attn_pool})`, `LateFusion(out_tokens={pool,concat})` + `EarlyFusion(Conv2d 4→3)`, `BurdenHead` (dual continuous+ordinal + laterality). **Unit tests** (`scripts/test_modules.py`) — all shapes + gradient flow PASS. **Integration** (`scripts/test_integration.py`, real 7B) — late(sliceformer,pool)+burden and early(mean_pool) both give finite report_loss at 576 visual tokens; **burden branch verified PARALLEL** (burden-only backward → projector grad = None, trunk grad ≠ None → never reaches the decoder); NoMask (burden off) keeps report path intact. Exit condition met.
- **WMH decision (2026-07-14): DROPPED from NeuroGround core** — GLI/MEN/MET (697 subjects) is the study; WMH lacks 4-sequence data (Stage 1 finding). §5/§7.4/§8 to be updated to remove WMH stratification (or note it as future single-sequence work).
- **Data-sourcing hardening (Tasks 1–3, 2026-07-14) — DONE** (`logs/task1_dataset_investigation.md`, `task2_textbrats_acquisition.md`, `task2b_textbrats_dedup.md`, `task3_nifti_loader_rebuild.md`): (T1) raw dataset audited — provenance = BraTS challenge images downloaded + joined by ID to AutoRG's `report_meta`; 697 confirmed at source; found mixed `.nii`/`.nii.gz` and mixed LPS/RAS (476/221, all +S). (T2) TextBraTS acquired → quarantined. (T2b) de-dup measured: 360/369 overlap BraTS2021 GLI, 62 leak into our pool, ≤3 uncertain-external → **unusable for validation**, excluded. (T3) `data.py` rebuilt on raw NIfTI (authoritative `report_meta`+`split_meta`+raw folders, both extensions, affine-aware axial-axis assertion, on-the-fly slicing); re-validated 697 / splits 487·69·141 / laterality 96%. **Finalized Stage-4 inventory = 697 GLI/MEN/MET.**
- **Stage 4 (Phase 1 — 5 training runs) — NOT STARTED** (next): needs a subject-level collator (batch imgs + report input_ids + burden targets), a training loop (LoRA on decoder + trainable trunk + report loss + burden loss), and per-run automatic+burden metrics. Runs in order NoMask → EarlyFusion → Pooling → NeuroGround-Core → MaskOracle.
