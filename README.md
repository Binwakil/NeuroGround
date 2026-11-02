# NeuroGround

**Multi-slice, multi-sequence vision-language grounding for brain tumor MRI report generation.**

NeuroGround encodes lesion-centered slices from **T1 / T1c / T2 / FLAIR** with a frozen 2D
encoder (CLIP ViT-L/14-336), aggregates cross-slice/cross-sequence context (SliceFormer + late
fusion, or a lighter early-fusion baseline), and decodes a grounded report with a LoRA-adapted
Vicuna-7B. Segmentation masks are used as **training-time-only** supervision (burden-extent
targets) and are **discarded at inference** — the model runs on MRI sequences alone.

> Standalone work — see [`PLAN.md`](PLAN.md) §0 for the standing rule (LesionSpeak/FedLesionSpeak
> are program history, never cited as evidence here). Program context and shared assets live in
> the [Brain-VLMs](../) workspace; base weights/data are in `../shared/`.

**This file is the complete investigation record** — every issue found, every fix attempted, and
every result, in the order they happened, so nothing has to be re-derived or re-discovered. `PLAN.md`
is the architecture/experiment plan; this file is what actually happened when it met real data,
real gradients, and real hardware.

---

## Status at a glance (2026-08-10)

**Headline finding: NeuroGround's Pooling architecture produces a well-trained, genuinely
discriminative visual representation (confirmed via cosine similarity, raw weight movement, and a
burden-head accuracy audit) that free-text report generation almost completely fails to use.**
Report generation collapses to a single fixed-point template regardless of the input image, even
at the checkpoint with the best-ever automatic metrics (ROUGE-L 39.01, BLEU-4 10.41, BERT-F1
74.04) — the clearest evidence in the whole investigation that automatic report-generation
metrics do not track grounding, and can move in the *opposite* direction from it. See
[§7 The mode-collapse investigation](#7-the-mode-collapse-investigation-the-core-story) for the
full chain of diagnostics that established this.

This is **not** a solved problem. It's a rigorously-characterized one: multiple plausible causes
(wiring bugs, LR mismatch, insufficient training budget, batch size) have been tested and ruled
out one at a time, each with its own clean single-variable experiment. What remains open is
addressed in [§9 Open questions / next steps](#9-open-questions--next-steps).

| Phase | Status |
|---|---|
| Data layer (raw NIfTI, laterality, dataset audit) | ✅ Done, hardened, re-verified twice |
| Stage 0–3 (env, modules, integration) | ✅ Done |
| Phase 0 feasibility | ✅ GO |
| Phase 1 core ablation (NoMask/EarlyFusion/Pooling/Core) | ⏸️ Paused mid-investigation — collapse found before the planned comparison could be trusted |
| Mode-collapse root-cause investigation | ✅ Extensive — see §7 |
| Self-conditioning prototype | ✅ Done, inconclusive-but-informative (§7.11) |
| Raw-NIfTI-vs-PNG normalization hypothesis | ✅ Checked directly, ruled out (§7.12) |
| Core / EarlyFusion-with-fixed-wiring | ⏳ Deliberately held pending direction |

---

## 1. Architecture (summary — see `PLAN.md` for full detail)

```
T1/T1c/T2/FLAIR volumes → lesion-centered slice selection → frozen CLIP ViT-L/14-336
   → [early: Conv2d(4→3) fusion] or [late: sequence-identity + SliceFormer + cross-seq attention]
   → LLaVA projector (1024→4096) → LoRA Vicuna-7B decoder → report
                                  ↘ parallel burden head (WT/TC/ET/edema extent + laterality)
```

Five planned Phase-1 conditions: **NoMask** (early fusion, mean-pool, no burden head — the
floor), **EarlyFusion** (+burden head), **Pooling** (late fusion, mean-pool, +burden head),
**NeuroGround-Core** (late fusion, SliceFormer, +burden head), **MaskOracle** (Core + masks at
inference, reference only). See `neuroground/train.py::CONDITIONS`.

---

## 2. Data layer

### 2.1 Raw-NIfTI dataset, not PNG

`neuroground/data.py` loads **raw NIfTI directly** — no precomputed PNG intermediate (PNGs would
crush the native 16-bit intensity range to 8-bit and fix the slice window as an export decision
rather than an ablation variable). Sourced from the **authoritative** files: `report_meta/BraTS_
{GLI,MEN,MET}/global_finding.json` (reports) and `split_meta/train_val_test_split.json` (splits),
not the earlier PNG-derived master inventory.

### 2.2 Task 1 — raw dataset investigation (`logs/task1_dataset_investigation.md`)

- **Sourcing confirmed:** images are the original BraTS/WMH challenge downloads, joined to
  AutoRG's report layer by subject ID — not shipped by AutoRG itself.
- **697 subjects confirmed at source** (GLI 230 / MEN 230 / MET 237; split train 487 / val 69 /
  test 141) — matches the earlier PNG-derived figure exactly.
- **Two source-data gotchas found, both handled in the loader:**
  - **Mixed file extensions:** 646 subjects `.nii`, 51 (`2023MET/MET--TrainingData2`) `.nii.gz`.
    A loader assuming `.nii` silently drops 51 MET subjects. `data.py::_resolve()` accepts both.
  - **Mixed orientation:** measured across all 697 — **476 LPS + 221 RAS, all +Superior**. (An
    earlier draft of this claim tied RAS to the 51 `.nii.gz` files specifically — that was wrong;
    orientation is independent of extension. Corrected in the Task 1 log.) Laterality is derived
    from the affine (`laterality_from_affine()`), not a fixed left/right rule — validated at
    **96–98% agreement** with report-stated side over 200+ cases (residual disagreement is
    midline/bilateral cases, not a real error).
- **S-axis directionality confirmed** (2026-07-14): all sampled LPS and RAS subjects have
  `affine[2,2] = +1.0` → higher z-index = Superior in both, so the lesion-centered slice window
  (z\*, z\*±1, z\*±2) is directionally consistent regardless of orientation.
- **WMH has no 4-sequence data at source** (T1+FLAIR only, binary mask, different IDs) — not a
  PNG-conversion loss. Dropped from the multi-sequence core (2026-07-14 decision).

### 2.3 Task 2 — TextBraTS acquired, quarantined (`logs/task2_textbrats_acquisition.md`, `task2b_textbrats_dedup.md`)

Acquired for possible external validation (HF `Jupitern52/TextBraTS` + Google Drive bundle, 369
BraTS2020 glioma subjects with independent reports), stored at
`../../external_validation/TextBraTS_pending_dedup/` — **outside** this repo, never merged into
training.

**De-duplication measured, not assumed:** built an intensity-invariant image fingerprint (strided
z-scored volume, cosine similarity; same-patient ≈1.000, different-patient ≈0.28 baseline — no
crosswalk CSV was available on disk, so this was the fallback method). Result: **360/369
TextBraTS patients overlap BraTS2021 GLI**, of which **62 are inside NeuroGround's own 230-subject
GLI pool** (direct leakage) and **13 of those 62 sit in the official test split** (usable later for
a dual-reference eval with zero split changes, if wanted). Only 0–3 patients are confidently
non-overlapping. **Verdict: TextBraTS cannot serve as a statistically meaningful external
validation set** — acquired-but-unusable, kept quarantined, at most a qualitative
paired-report-style reference (never a validation metric, per `PLAN.md` §0).

### 2.4 Task 3 — loader rebuilt on raw NIfTI, re-validated (`logs/task3_nifti_loader_rebuild.md`)

Consolidated all of the above into the current `data.py`: both extensions, affine-aware
orientation, on-the-fly slicing (no PNG). Re-verified end-to-end: 697 subjects, splits
487/69/141, 476 LPS/221 RAS, laterality 96%. **This is the finalized inventory the Stage-4
collator consumes.**

---

## 3. Environment & Phase 0 feasibility

`lesionspeak_clean` conda env — torch 2.1.2+cu121, transformers 4.37.2, peft 0.6.2, nibabel. Base
weights (`../shared/models/llava-v1.5-7b`) + CLIP ViT-L/14-336 (HF cache) load offline. Two RTX
3090s (24GB), single GPU per job (`CUDA_VISIBLE_DEVICES=1` by convention; GPU 0 also used for
parallel diagnostics when GPU 1 is occupied by a training run).

**Phase 0 (2026-07-12):** full forward+backward through the real trunk (frozen CLIP + LLaVA
projector + SliceFormer + late fusion) on one RTX 3090. Base model 13.22GB. `pool` fusion (576
visual tokens): **peak 16.99GB — GO**. `concat` fusion (2304 tokens): OOMs >24GB (memory-gated
ablation only, never the default).

---

## 4. Stage 0–3 — scaffold, modules, integration

- **Stage 0:** repo structure, `configs/base_config.yaml` (locked LoRA/architecture params).
- **Stage 1:** data audit (§2 above).
- **Stage 2:** Phase 0 gate — passed.
- **Stage 3:** all five trainable modules (`sequence_identity`, `sliceformer`/pooling aggregator,
  `late_fusion`, `early_fusion`, `burden_head`) + assembled `neuroground_core.py`. Unit-tested
  (`scripts/test_modules.py`) and integration-tested on the real 7B (`scripts/test_integration.py`):
  both fusion paths give finite report loss at 576 tokens; **burden branch confirmed structurally
  parallel** (burden-only backward gives the projector/decoder zero gradient, the trunk nonzero);
  NoMask (burden off) leaves the report path intact.

---

## 5. Stage 4 — training infrastructure

- `neuroground/dataset.py` — subject-level `Dataset` + `collate_fn` (padded batching with a real
  `attention_mask`, burden targets alongside images/report tokens).
- `neuroground/train.py` — `build_model()` (LoRA decoder + trainable trunk), `split_param_groups()`
  (per-group LR), `make_warmup_scheduler()`, `train_step()`, `burden_loss()`.
- `neuroground/evaluate.py`, `neuroground/metrics.py` — BLEU-1/4 (NLTK sentence-level), ROUGE-L,
  BERTScore-F1 (`bert-base-uncased`, raw), burden MAE + grade accuracy.
- `neuroground_core.py::generate_report()` — manual KV-cached greedy decode (LLaVA's own
  `generate()` rejects `inputs_embeds`, so this bypasses it), with `repetition_penalty` and an
  optional `prompt_text` for self-conditioning (added 2026-08-10, §7.9).
- `scripts/train_neuroground.py` — the epoch loop: gradient accumulation, per-epoch checkpoint
  preservation (`checkpoints/phase1_<condition>_ep{N}` — every epoch, not just best-so-far, since
  losing intermediate checkpoints once already blocked a timeline probe, §7.6), differential
  per-group LR, explicit `--seed`.
- **Smoke-tested (2026-07-17):** optimizer-inclusive VRAM (AdamW state + real steps, not just
  forward+backward) — 16.92GB for NeuroGround-Core, the heaviest config, at batch=1.

---

## 6. Run 1 (NoMask) — first sign of trouble

First real training run: NoMask, 3 epochs, shared LR 2e-4. Automatic metrics looked reasonable
(best val ROUGE-L 37.27), decode path verified working (coherent radiology-style English, ruling
out a broken generation loop). **But a manual read of the actual generated text showed
near-identical reports across four different-lesion subjects** — generic templates with heavy
intra-report repetition. This is where the investigation that occupies the rest of this document
began.

---

## 7. The mode-collapse investigation (the core story)

### 7.1 Architecture verification — ruled out a wiring bug (first attempt)

Built a code-verified architecture diagram (tensor shapes traced from a live forward pass) and
confirmed: visual tokens genuinely reach `inputs_embeds` (not dropped/placeholder), the burden
branch is genuinely parallel. **Localization probe** (frozen CLIP raw output → post-pool →
post-projector) found the collapse originates at the **frozen projector**, not CLIP — CLIP's own
output was *more* discriminative than the input (cosine 0.879 vs 0.931), ruling out a
frozen-encoder domain gap at that point.

### 7.2 Projector fix attempt — failed

Per the standalone rule, could not import LesionSpeak's MRI-adapted projector — unfroze
NeuroGround's *own* projector, trained jointly at the shared 2e-4 LR. **Result: made it worse.**
Cosine went from ~0.88–0.91 (frozen) to 0.92–1.000 depending on architecture — Core reached an
almost-exact 1.0000 (verified via raw L2 distance, not just cosine, to rule out an
outlier-activation artifact: relative L2 diff between subjects was 0.09%, genuinely near-total
collapse). Pattern: **discriminability got monotonically worse as more trainable capacity was
added** (frozen 0.88–0.91 → trainable projector 0.92 → +fusion 0.995 → +burden head 1.000) — the
opposite of what a frozen-encoder-capacity story predicts.

### 7.3 Diagnosis: LR mismatch, not capacity

That monotonic-with-capacity pattern pointed at an **optimization shortcut**, not an encoder
limit: all freshly-initialized modules (projector, SliceFormer, fusion, burden head) were sharing
LoRA's 2e-4 rate, tuned for adapting an *already-pretrained* decoder, not randomly-initialized
modules. **Fix:** per-parameter-group LR — LoRA kept at 2e-4, every fresh module dropped to a much
lower rate with linear warmup (`split_param_groups()`, `make_warmup_scheduler()`).

### 7.4 NoMask confirmation — worked, with an important caveat

- **2e-5:** avoided collapse (cosine 0.8894, in the healthy 0.879–0.912 range) but the fresh
  trunk barely moved from init (0.01–0.02% weight change over 3 epochs) — technically
  non-collapsed only because it never learned enough to collapse.
- **8e-5:** real learning (0.05–0.39% weight movement) *and* healthy cosine (0.8374). **But the
  manual read still showed generic templates** — cosine restored ≠ report grounded. First
  appearance of the **metrics-vs-grounding gap** that recurs throughout this investigation.

### 7.5 Generality test — Pooling and Core both collapse too

Extended to Pooling (fusion capacity, no burden) and EarlyFusion (NoMask + burden head, **later
found to be invalid** — see §7.7) at 8e-5. **Both collapsed** (Pooling cosine 0.9954, Core-config
1.0000) — *worse* than NoMask at the same LR. Training-label distribution check ruled out simple
majority-class prediction (train-set "left frontal lobe" is only 10.9%, not dominant); a
**zero-image control** (blank input) produced near-identical text to the real image for the same
subject — direct evidence the decoder wasn't meaningfully conditioning on content, independent of
cosine. A **light-noise control** did change the output — ruling out total input-blindness, but
showing the sensitivity wasn't to *meaningful* content.

### 7.6 The early-fusion wiring bug (a genuinely separate, deeper issue)

While comparing gradient magnitudes between report_loss and burden_loss on the shared trunk
(testing whether burden's gradient was being "drowned out"), a `retain_grad()` call **crashed**
with `requires_grad=False` on the fork tensor. **The crash was the finding, not an obstacle** —
`torch.no_grad()` wraps the CLIP forward call inside `CLIPVisionTower.forward()` in the vendored
LLaVA harness itself (a decorator on the wrapper class, independent of any call-site `no_grad`
usage). For the **early-fusion path** (NoMask, EarlyFusion), `early_fusion.conv` sits *upstream*
of that call with nothing else trainable in between — so it had **zero gradient path from either
loss, in every run to date**. Verified: `fused.requires_grad == False`; `early_fusion.conv.weight.
grad is None` after real backward calls from both losses. The late-fusion path (Pooling/Core) was
never affected — `sequence_identity`'s learnable embedding sits *after* the no-grad CLIP call,
re-establishing a genuine gradient connection independently.

**Retroactive consequence:** `early_fusion.conv`'s exact 0.000000% weight movement, seen in every
prior NoMask/EarlyFusion run and initially misread as "fast convergence," was never convergence —
the parameter was simply never connected. Every EarlyFusion burden-head test run before this fix
is **uninterpretable** for that reason: burden_loss had no path to the shared trunk either, so
"burden doesn't help" was never actually tested there.

**Fix** (`neuroground_core.py::_clip_grad`): bypass the decorated wrapper by calling the raw,
undecorated `CLIPVisionModel` + `feature_select()` directly (CLIP's own weights stay frozen — this
only restores the chain-rule path *through* them). This surfaced a **second** issue: backward
through CLIP's 24 layers, never previously required, pushed VRAM to 22.35/23.3GB free — a
`CUDNN_STATUS_NOT_INITIALIZED` at backward time turned out to be that OOM surfacing as a
misleading cuDNN error (confirmed: CLIP backward works fine in isolation; `torch.cuda.mem_get_
info` showed 0.04GB free right before the crash). Solved with `torch.utils.checkpoint` around
CLIP's own forward. **Verified fixed and fully re-tested:** `fused.requires_grad=True`,
`early_fusion.conv` gets real comparable-magnitude gradients from both losses (report=23.1,
burden=8.1), CLIP's own weights confirmed still frozen, all conditions smoke-test clean at
14.9–15.5GB with **zero regression on Pooling/Core** (their code path was untouched).

### 7.7 The Pooling LR search — non-monotonic, and the value of a seed check

With the wiring bug fixed and confirmed irrelevant to Pooling, tested Pooling's own LR
independently (not reusing NoMask's 8e-5 — more fresh capacity, per §7.2's pattern):

| fresh_lr | Per-token cosine | Note |
|---|---|---|
| 4e-5 | 0.9231 | real weight movement, partial improvement |
| 8e-5 | 0.9446 | **worse**, not better — non-monotonic |

Rather than guess whether this reversal was real or single-run noise, **re-ran 4e-5 with an
explicit different seed** (777) — first uncovering that **no run in the entire investigation had
ever set an explicit seed** (fixed as part of this check, `--seed` added to the training script).
Result: seed2's cosine (0.9223) landed within **0.0008** of the original 4e-5 run (0.9231) — a
noise floor **~27× smaller** than the 4e-5-vs-8e-5 gap (0.021). **Conclusion: the reversal is
real, not noise** — this also retroactively validates every earlier single-run LR comparison in
the investigation, since it establishes what the actual noise floor at this scale looks like.

### 7.8 The epoch-extension test — the most important negative result

Per the confirmed-real 4e-5 result, tested whether Pooling's larger fresh trunk (46.7M params, vs
NoMask's 21M) simply needed more optimizer steps: same LR/seed, **10 epochs** instead of 3.
(First attempt was killed by an external session interruption at epoch 7 — no bug, GPU came back
clean; relaunched from scratch for a coherent single run rather than an approximate resume with no
saved optimizer state.)

| Epoch | Cosine | ROUGE-L | Manual read |
|---|---|---|---|
| 3 | 0.9223–0.9231 | 32.37 | 2-cluster collapse |
| 5 (halfway) | **0.8988** (healthy range) | 32.96 | 5/6 collapsed, **1 subject (00590) broke free with correct laterality+location** |
| 10 (final) | **0.8724** (better than NoMask's own 0.8374) | **39.01** (best of any run) | **6/6 fully collapsed**, incl. 00590 — the epoch-5 correct case reversed |

**This is the decisive negative result of the investigation.** Cosine and weight movement (0.53–
3.93% from init, the largest of any run) both say the visual representation is genuinely
well-trained by epoch 10 — better than NoMask's own working checkpoint. Automatic metrics hit
their best values of the entire investigation at this exact checkpoint. **And free-text output is
more completely collapsed than at any earlier epoch**, including the reversal of the one genuine
partial success (subject 00590) seen at the halfway point. The model isn't converging toward
grounding with more training — it's converging with increasing confidence into arbitrary wrong
answers. **Concretely quantified: ROUGE-L/BLEU-4/BERTScore all hit best-ever values at precisely
the checkpoint where text-level grounding was most collapsed** — a clean, citable demonstration of
the metrics-vs-grounding gap for the eventual manuscript's motivation section, independent of how
the rest of this resolves.

### 7.9 Batch size — a real infrastructure bug found, then a hardware ceiling

Per the pre-registered next lever (every run to date used `batch=1`, with `grad_accum` only
*sequentially* accumulating single-subject gradients, never jointly batching different subjects):

- **Found and fixed a real, separate bug before testing:** `forward()` accepted an
  `attention_mask` parameter but never used it — harmless at batch=1 (nothing to pad), but would
  have silently corrupted attention/gradients the moment real padding entered the picture at
  batch>1. Fixed in `neuroground_core.py` and `train_step`.
- **Genuine batch>1 does not fit in 24GB — for either architecture.** Pooling OOMs at batch=4 and
  even batch=2. NoMask (the lightest possible config — no SliceFormer, no late fusion) **also
  OOMs at batch=2** on the first clean attempt, ruling out "Pooling's extra capacity is the
  bottleneck" — this is a decoder-scale hardware ceiling, not an architecture-specific one.
  Per the pre-agreed time-box (stop after one clean attempt if it needs its own multi-round
  debugging), this was reported rather than pursued further with memory-optimization side-quests
  that would themselves become confounds.

### 7.10 Burden-head accuracy audit — split finding

Diagnosed whether the burden head's *own* predictions (not free text) track truth, on the fully-
collapsed epoch-10 Pooling checkpoint, no training:

- **6-subject sample looked fully collapsed too** (predicted "right" for all 6) — but this
  **overstated** the degree of collapse. On the **full 69-subject val set**, the raw prediction
  distribution is right=55/left=14 (skewed, not constant), and accuracy compared against the
  correct **naive majority-class baseline** (not raw accuracy alone) tells a nuanced story:
  - **Laterality: only marginal signal** — 59.4%/62.5% vs. 56.5%/56.2% naive baselines (+2.9 to
    +6.3 points). Free text's own raw laterality accuracy on the 6-subject sample, corrected from
    an initial "~0/6" framing, is actually 3/6 (50%) — coincidental, and **exactly at** that
    sample's own 50/50 naive baseline. Both channels carry ~zero real laterality signal; burden's
    is just less visibly a hard constant.
  - **Burden grade (extent): real, substantial signal** — WT +27.6, TC +21.7, ET +13.1, edema
    +26.1 points above naive baseline. **Confirmed broadly distributed, not concentrated in easy
    cases**, via a full per-subregion confusion-matrix breakdown: non-majority-class recall is
    genuinely strong across most grades (0.5–0.82), with one specific, consistent weak spot — the
    most extreme burden grade is systematically *under-called* by one level (a conservative
    near-miss, not random noise).
- **Conclusion:** the burden head's internal representation captures real, usable information
  about lesion extent that free-text generation expresses essentially none of — but not for
  laterality, which is unreliable in both channels.

### 7.11 Self-conditioning prototype — a third outcome, not a clean win or loss

Per §7.10's finding, prototyped feeding the burden head's own grade predictions (extent only —
explicitly excluding laterality) back into the prompt as text, before free generation, on the
existing epoch-10 checkpoint (no retraining; `generate_report(..., prompt_text=...)`, added
2026-08-10).

- **Generation changed in 6/6 cases** the moment any text was injected — ruling out "no
  difference even with real signal," one of the two originally-anticipated outcomes.
- **But the change is not coherent, grounded conditioning.** The model sometimes echoed the
  injected text back verbatim rather than building on it; other times produced content unrelated
  to the injected values or even to MRI (e.g. PET/nuclear-medicine terminology). A synthetic
  "minimal" vs. "extensive" contrast on the same image produced different outputs, but the
  *direction* of difference didn't track the *meaning* of the injected text.
- **Interpretation:** the decoder is not input-deaf (any foreign token sequence knocks it off its
  fixed point), but it has never once seen a text-prefix conditioning pattern during training —
  so injected context is genuinely out-of-distribution, treated as "something to continue from,"
  not "information to incorporate." Weak-but-real evidence the mechanism is worth pursuing
  *if trained with the pattern present*, not as a zero-shot inference-time patch.

### 7.12 Raw-NIfTI-vs-PNG normalization — checked and ruled out (2026-08-10)

Raised as a hypothesis: is the collapse caused by using raw NIfTI (this project) instead of
LesionSpeak's precomputed, percentile-clipped 8-bit PNGs? Checked directly rather than assumed,
at two levels:

- **CLIP-output level (already established, §7.1):** frozen CLIP's output was *more*
  discriminative than its own input (cosine 0.879 vs 0.931) — the opposite of what input-quality
  degradation would produce.
- **Pixel level (new, this section):** pulled the exact tensor CLIP sees for 4 real subjects and
  compared against LesionSpeak's actual `normalize_to_uint8()` (`LesionSpeak/scripts/render_
  lesionspeak_pngs.py`) applied to the identical raw slices. **The one real difference found:**
  LesionSpeak's percentile is computed over the *full* array, including the ~69–77% zero-valued
  skull-stripped background, which pins its low clip to 0.0 and pushes its high clip down —
  causing it to over-saturate **3.2–4.3% of tissue pixels to pure white**, with 0% clipped at the
  dim end. NeuroGround's percentile is computed over *nonzero tissue pixels only*, giving a clean,
  symmetric **1.0%/1.0%** clip at both ends — the more correct contrast stretch of the two.
  Visually, both renderings are equally clear and clearly-contrasted brain MRI slices with the
  lesion visible; neither is washed out or information-poor (compared side-by-side on real
  subjects, not just via summary statistics).

**Verdict: not the cause, and the specific difference found cuts slightly the other way** — if
anything, NeuroGround's normalization is marginally more careful than LesionSpeak's, not less.
Also worth noting: LesionSpeak's own PNG-based pipeline was not immune to this general class of
problem either — its documented **modality-expression collapse** (falling back to generic phrasing
once a training-time hint is removed) is a different manifestation of the same underlying pattern,
a decoder defaulting to a language prior over available visual/hint information. That the same
failure family shows up on both pipelines is further evidence the image format isn't the deciding
variable.

---

## 8. Methodology notes (how this investigation was actually run)

A few disciplines proved load-bearing enough to be worth stating explicitly, since they're easy to
skip under time pressure and each one caught something real:

- **A crash can be the finding.** The `retain_grad()` `RuntimeError` in §7.6 was not a bug to code
  around — it was PyTorch correctly reporting that the premise of the question ("compare gradient
  magnitudes") was false, because no gradient path existed. Suppressing it would have left the
  wiring bug undiscovered indefinitely.
- **Verify numerical results, don't just trust a summary statistic.** Cosine similarity alone was
  twice insufficient: an exact 1.0000 (§7.2) needed a raw-L2-distance check to rule out an
  outlier-activation artifact before it could be trusted as "real collapse"; a stable-looking
  4e-5-vs-8e-5 comparison (§7.7) needed an explicit seed-repeat before the reversal could be
  trusted as signal rather than noise.
- **Report the correct baseline, not the raw number.** Burden-head "59% accuracy" (§7.10) is
  meaningless without knowing the naive majority-class baseline is 56.5% — the same number can
  read as either "real signal" or "no better than guessing" depending on what it's compared
  against. This applies symmetrically: free text's coincidental 50% laterality "accuracy" looks
  like partial success until compared against its own sample's 50% naive baseline.
  Automatic metrics (ROUGE-L etc.) can *actively mislead* about grounding — §7.8's best-ever
  metrics landing exactly at the most-collapsed checkpoint is the sharpest example.
- **Single-variable discipline, held under real pressure to shortcut.** Every fix (differential
  LR, wiring, batch size) was tested in isolation, with previously-working configurations held
  constant, even when a faster multi-variable change would have been tempting.
- **Fix infrastructure bugs when found, even mid-investigation, and flag the retroactive scope.**
  The seed-control gap and the `attention_mask` no-op were both fixed the moment they were found,
  each accompanied by an explicit statement of which prior results were and weren't affected by
  the gap.

---

## 9. Open questions / next steps

Nothing below has been decided — this is a menu of what the investigation has *earned the right to
test*, not a recommendation to run all of it.

- **Train with self-conditioning present**, rather than bolted on zero-shot (§7.11) — the natural
  extension of the one lever (burden extent, not laterality) shown to carry real signal.
- **Core** — never tested with the wiring fix, differential LR, or attention-mask fix all present
  simultaneously; held throughout this investigation in favor of resolving Pooling first.
- **EarlyFusion, re-run post-wiring-fix** — the original burden-head test on this condition was
  invalid (§7.6); a clean re-run is now possible but was deprioritized behind the Pooling capacity
  question.
- **Batch size at real scale** — blocked by a genuine 24GB hardware ceiling (§7.9), not
  investigated further; would need multi-GPU sharding or a smaller/quantized decoder to test.
- **Laterality specifically may need a different mechanism entirely** — both the free-text and
  burden-head channels show it near chance-level; extent/grade signal doesn't imply laterality
  will follow the same fix.

---

## 10. Repository layout

```
NeuroGround/
├── README.md                        # this file — complete investigation record
├── PLAN.md                          # authoritative architecture/experiment plan (+ living log)
├── neuroground/
│   ├── data.py                      # raw-NIfTI subject index + multi-slice loader + burden targets
│   ├── dataset.py                   # subject-level Dataset + collate_fn (padded batching)
│   ├── train.py                     # build_model, param groups, warmup scheduler, train_step
│   ├── evaluate.py, metrics.py      # eval loop; BLEU/ROUGE/BERTScore + burden MAE/grade-acc
│   └── models/
│       ├── neuroground_core.py      # assembled model: trunk, forward, generate_report (+self-cond)
│       ├── sequence_identity.py, sliceformer.py, late_fusion.py, early_fusion.py, burden_head.py
├── scripts/
│   ├── build_inventory.py           # Stage 1 data audit
│   ├── test_modules.py, test_integration.py   # Stage 3 unit + integration tests
│   ├── smoke_test.py                # optimizer-inclusive VRAM check
│   ├── train_neuroground.py         # main training entry point
│   ├── reprobe_collapse.py          # dual-granularity cosine probe + generation read
│   └── selfcond_prototype.py        # §7.11 self-conditioning prototype
├── phase0_feasibility.py            # Phase 0 VRAM probe
├── logs/                            # Task 1/2/2b/3 reports (data-layer investigation)
├── checkpoints/                     # phase1_<condition>[_<variant>][_ep{N}]/ — see below
└── results/                         # phase0_feasibility.json, etc.
```

**Checkpoint naming**, since many variants accumulated during the LR/seed/epoch search:
`checkpoints/phase1_<condition>_<variant>_ep{N}` for every epoch, plus `phase1_<condition>_
<variant>` (no suffix) for the best-val-ROUGE-L checkpoint. Key ones referenced above:
`phase1_NoMask_lr8e5_ep3` (§7.4), `phase1_Pooling_lr4e5_10ep_ep{5,10}` (§7.8, the central
result), `phase1_EarlyFusion_lr8e5_ep3` (§7.5, now known invalid per §7.6).

---

## 11. Data & models

- **Base weights:** LLaVA-1.5-7B + CLIP ViT-L/14-336, from `../shared/models/` (not redistributed
  here).
- **Imaging data & reports:** BraTS-derived (GLI/MEN/MET), subject to the original data-use
  agreements — not redistributed. See §2 for full sourcing/completeness detail.
- **TextBraTS:** acquired but quarantined outside this repo (§2.3) — never merged.

## 12. Reproducing key diagnostics

```bash
# data layer self-test
python neuroground/data.py --n_slices 3 --cohort GLI

# Phase 0 VRAM feasibility
CUDA_VISIBLE_DEVICES=1 python phase0_feasibility.py --n_slices 3 --configs pool concat

# Stage 3 unit + integration tests
python scripts/test_modules.py
CUDA_VISIBLE_DEVICES=1 python scripts/test_integration.py

# optimizer-inclusive VRAM smoke test
CUDA_VISIBLE_DEVICES=1 python scripts/smoke_test.py --condition NeuroGroundCore --steps 3

# train one condition (differential LR, per-epoch checkpoints, explicit seed)
CUDA_VISIBLE_DEVICES=1 python scripts/train_neuroground.py --condition Pooling --epochs 10 \
  --lora_lr 2e-4 --fresh_lr 4e-5 --warmup_ratio 0.08 --seed 777

# dual-granularity collapse re-probe on a trained checkpoint
CUDA_VISIBLE_DEVICES=1 python scripts/reprobe_collapse.py --condition Pooling \
  --ckpt checkpoints/phase1_Pooling_lr4e5_10ep_ep10 --n 8

# self-conditioning prototype
CUDA_VISIBLE_DEVICES=1 python scripts/selfcond_prototype.py
```
