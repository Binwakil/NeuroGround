"""NeuroGround training assembly (Stage 4): build model (LoRA decoder + trainable trunk),
burden loss, and a single train step. Shared by the smoke test and the full training loop.
"""
import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

HARNESS = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/external_llava_train"
MODEL = "/data/Projects/llava-tumor-baseline/Brain-VLMs/shared/models/llava-v1.5-7b"
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

from .models.neuroground_core import NeuroGroundCore

# the five Phase-1 conditions (PLAN §6)
CONDITIONS = {
    "NoMask":         dict(aggregation="mean_pool",  fusion="early", use_burden=False),
    "EarlyFusion":    dict(aggregation="mean_pool",  fusion="early", use_burden=True),
    "Pooling":        dict(aggregation="mean_pool",  fusion="late",  use_burden=True),
    "NeuroGroundCore": dict(aggregation="sliceformer", fusion="late", use_burden=True),
    # MaskOracle = NeuroGroundCore config; mask-at-inference handled at eval time (reference only)
}


def build_model(condition="NeuroGroundCore", device="cuda:0", dtype=torch.bfloat16,
                lora_r=32, lora_alpha=64, grad_checkpointing=True, train_projector=True):
    """Load LLaVA-1.5-7B, wrap the decoder with LoRA, assemble NeuroGroundCore with a
    trainable multi-slice/multi-sequence trunk. Returns (core, tokenizer, trainable_params).
    Runs in bf16 (Ampere-native, fp32 range) — pure fp16 + AdamW NaNs without a loss scaler."""
    from llava.model.builder import load_pretrained_model
    from peft import LoraConfig, get_peft_model

    tok, model, _, _ = load_pretrained_model(MODEL, None, "llava-v1.5-7b",
                                             device_map=None, device=device)
    model.to(device=device, dtype=dtype)              # fp16 load -> bf16 (stable training)
    for p in model.parameters():
        p.requires_grad_(False)                       # freeze the 7B
    vt = model.get_vision_tower()
    if hasattr(vt, "is_loaded") and not vt.is_loaded:
        vt.load_model()
    vt.to(device=device, dtype=dtype)
    projector = model.get_model().mm_projector   # keep a ref; peft doesn't replace this module

    if grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()            # needed so checkpointing tracks inputs_embeds

    # LoRA on the LM only (vision tower / projector untouched)
    lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)               # decoder now has trainable LoRA
    # get_peft_model() matches target_modules ("q_proj"/"k_proj"/"v_proj"/...) by NAME across the
    # WHOLE model tree, and CLIP's attention layers happen to share that naming convention with
    # the LM -> LoRA silently gets injected into the vision tower too. Verified inert in every
    # run so far (encode_visual's CLIP forward always runs under torch.no_grad(), so these never
    # received a gradient; lora_B stayed exactly 0, so CLIP's output was genuinely unchanged) —
    # but force-freeze explicitly so param-group accounting is correct rather than accidentally
    # safe. Freezing the live vt object (not by name-matching) catches it regardless of prefix.
    for p in vt.parameters():
        p.requires_grad_(False)
    if train_projector:
        # Localization probe (2026-07-14) put the mode collapse at the frozen projector, not CLIP.
        # Fix per the standalone rule: train NeuroGround's OWN projector jointly — never import one.
        # Must run AFTER get_peft_model, which re-freezes all non-adapter params.
        for p in projector.parameters():
            p.requires_grad_(True)

    cfg = CONDITIONS[condition]
    core = NeuroGroundCore(vt, projector, model, tok,
                           aggregation=cfg["aggregation"], fusion=cfg["fusion"],
                           use_burden=cfg["use_burden"], out_tokens="pool")
    # move the new trainable trunk modules to device/dtype (decoder/vt/projector already placed)
    for m in (core.aggregator, getattr(core, "seq_id", None), getattr(core, "late_fusion", None),
              getattr(core, "early_fusion", None), core.burden_head):
        if m is not None:
            m.to(device=device, dtype=dtype)
    core.clip_mean = core.clip_mean.to(device); core.clip_std = core.clip_std.to(device)

    trainable = [p for p in core.parameters() if p.requires_grad]
    return core, tok, trainable


def split_param_groups(core, lora_lr=2e-4, fresh_lr=2e-5):
    """Split trainable params into two optimizer groups:
      - 'lora'  : the decoder's LoRA adapter weights (params under core.decoder.*) -> lora_lr
      - 'fresh' : every freshly-initialized or newly-unfrozen module - projector, sequence-id,
                  SliceFormer/aggregator, early/late fusion, burden head -> fresh_lr (default 10x
                  lower). These modules start from random init or an init never tuned for this
                  LR, unlike LoRA which was designed for 2e-4 on an already-pretrained decoder.
    Single-variable diagnostic (2026-07-19): isolates whether the collapse is an LR-mismatch
    artifact for freshly-initialized modules, vs. a burden-loss or capacity issue.
    """
    lora_params, fresh_params = [], []
    for n, p in core.named_parameters():
        if not p.requires_grad:
            continue
        (lora_params if n.startswith("decoder.") else fresh_params).append(p)
    groups = [
        {"params": lora_params, "lr": lora_lr, "name": "lora"},
        {"params": fresh_params, "lr": fresh_lr, "name": "fresh"},
    ]
    return groups


def make_warmup_scheduler(optimizer, total_steps, warmup_ratio=0.08):
    """Linear warmup 0->1 over warmup_ratio*total_steps for the 'fresh' group only, then
    constant. The 'lora' group stays constant (lambda=1.0) throughout — unchanged from before."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lora_lambda(step):
        return 1.0

    def fresh_lambda(step):
        if step >= warmup_steps:
            return 1.0
        return step / warmup_steps

    lambdas = []
    for g in optimizer.param_groups:
        lambdas.append(lora_lambda if g.get("name") == "lora" else fresh_lambda)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas), warmup_steps


def burden_loss(pred, batch, device):
    """MSE on continuous fractions + CE on ordinal grades + CE on laterality."""
    frac = F.mse_loss(pred["frac"].float(), batch["burden_frac"].to(device))
    G = pred["grade_logits"].shape[-1]
    grade = F.cross_entropy(pred["grade_logits"].reshape(-1, G).float(),
                            batch["burden_grade"].to(device).reshape(-1))
    lat = F.cross_entropy(pred["lat_logits"].float(), batch["burden_lat"].to(device))
    return frac + grade + lat


def train_step(core, batch, device, dtype=torch.bfloat16, burden_weight=0.5):
    imgs = batch["imgs"].to(device, dtype)
    out = core(imgs, batch["input_ids"].to(device), labels=batch["labels"].to(device),
              attention_mask=batch["attention_mask"].to(device))
    loss = out["report_loss"]
    parts = {"report": float(out["report_loss"])}
    if out["burden"] is not None:
        bl = burden_loss(out["burden"], batch, device)
        loss = loss + burden_weight * bl
        parts["burden"] = float(bl)
    parts["total"] = float(loss)
    return loss, parts
