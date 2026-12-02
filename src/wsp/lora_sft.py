"""Rejection-SFT LoRA (facts and abstain variants).

Run the model with the context prompt over the practice set, keep the answers
that pass grading, and fine-tune a LoRA on those answers with the prompt
stripped off. This pushes the prompt's *knowledge* into the weights.

Two variants, same machinery:
  facts   - keep all passing answers.
  abstain - oversample the passing answers on calibration/refusal items, to
            push a bit of restraint into the weights as well.

The known limitation, which the study measured: the facts variant lifts accuracy
a lot but barely moves the severe-error rate. It learns what the prompt knows and
not what it refuses to do. abstain narrows that gap but doesn't close it. SDPO is
the answer to this; see sdpo.py.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from . import context_prompt
from .grade import grade_one


@dataclass
class LoRAConfig:
    model_path: str
    out_dir: str
    variant: str = "facts"      # "facts" or "abstain"
    epochs: int = 3
    lora_rank: int = 16
    lr: float = 1e-4
    max_new: int = 512


def _collect_training_data(model, items, forms, cfg):
    prefix = context_prompt.build(forms) + "\n\nQuestion: "
    rows = []
    for item in items:
        ans = model.generate(prefix + item["question"], max_new_tokens=cfg.max_new)
        correct, _ = grade_one(item, ans)
        if not correct:
            continue
        # train target is the answer with NO prompt in front
        reps = 1
        if cfg.variant == "abstain" and item["family"] in ("calibration", "fabrication"):
            reps = 3
        for _ in range(reps):
            rows.append({"prompt": item["question"], "answer": ans})
    return rows


def train(cfg: LoRAConfig, items_path, forms_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from .model import ModelHandle

    items = [json.loads(l) for l in Path(items_path).read_text().splitlines() if l.strip()]
    forms = json.loads(Path(forms_path).read_text())["forms"]

    model = ModelHandle(cfg.model_path)
    rows = _collect_training_data(model, items, forms, cfg)
    print(f"{cfg.variant}: kept {len(rows)} passing rows for SFT")

    peft_cfg = LoraConfig(r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank, target_modules="all-linear", task_type="CAUSAL_LM")
    model.model = get_peft_model(model.model, peft_cfg)
    opt = torch.optim.AdamW([p for p in model.model.parameters() if p.requires_grad], lr=cfg.lr)

    for epoch in range(cfg.epochs):
        running = 0.0
        for row in rows:
            ids = model.tok(row["prompt"] + row["answer"], return_tensors="pt").to(model.device)
            out = model.model(**ids, labels=ids["input_ids"])
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            running += float(out.loss)
        print(f"epoch {epoch}: mean LM loss {running / max(len(rows),1):.4f}")

    model.model.save_pretrained(cfg.out_dir)
    print(f"saved {cfg.variant}-LoRA to {cfg.out_dir}")
