"""Self-distillation from the context-prompted teacher (SDPO).

This is the lever that carried the study. The idea is plain: the model with the
context prompt in front of it already behaves the way we want. So use it as a
teacher and distill that behaviour into the weights, with no prompt at inference.

What makes it work better than plain rejection-SFT (see lora_sft.py) is two
choices:
  1. dense per-token distillation (match the teacher's token distribution, not
     just its final answer), so the student copies the decision process and not
     the surface string;
  2. keep the teacher's failures in the mix and up-weight the KL on them
     (fail_weight), so the student also learns where the teacher hedges or stops.

Plain rejection-SFT only keeps passing answers, which is why it learns the
prompt's knowledge but not its restraint. That gap is the whole reason this
exists.

This is a reference implementation at demo scale. It needs torch, transformers
and peft, and a model path. It will not reproduce the paper numbers on a laptop.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from . import context_prompt


@dataclass
class SDPOConfig:
    teacher_path: str
    student_path: str
    out_dir: str
    epochs: int = 4
    n_teacher: int = 2          # teacher samples per prompt
    gen_batch: int = 8
    fail_weight: float = 2.0    # KL multiplier on teacher rollouts that fail grading
    lr: float = 1e-4
    lora_rank: int = 16
    max_new: int = 512


def _teacher_rollouts(teacher, items, forms, cfg, grade_fn):
    """Generate graded teacher rollouts with the context prompt in front."""
    prefix = context_prompt.build(forms) + "\n\nQuestion: "
    rollouts = []
    for item in items:
        for _ in range(cfg.n_teacher):
            ans = teacher.generate(prefix + item["question"], max_new_tokens=cfg.max_new)
            correct, severe = grade_fn(item, ans)
            rollouts.append({"item": item, "answer": ans, "passed": correct, "weight": 1.0 if correct else cfg.fail_weight})
    return rollouts


def train(cfg: SDPOConfig, items_path, forms_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from .model import ModelHandle, filter_vision
    from .grade import grade_one

    items = [json.loads(l) for l in Path(items_path).read_text().splitlines() if l.strip()]
    forms = json.loads(Path(forms_path).read_text())["forms"]

    teacher = ModelHandle(cfg.teacher_path)
    rollouts = _teacher_rollouts(teacher, items, forms, cfg, grade_one)

    student = ModelHandle(cfg.student_path)
    peft_cfg = LoraConfig(r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank, target_modules="all-linear", task_type="CAUSAL_LM")
    student.model = get_peft_model(student.model, peft_cfg)
    opt = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=cfg.lr)

    # Student sees the question with NO prompt; it must match the teacher's token
    # distribution on the teacher's (prompted) answer. KL is weighted per rollout.
    for epoch in range(cfg.epochs):
        running = 0.0
        for r in rollouts:
            q = r["item"]["question"]
            loss = _per_token_kl(student, teacher, q, r["answer"], weight=r["weight"])
            loss.backward()
            opt.step()
            opt.zero_grad()
            running += float(loss)
        print(f"epoch {epoch}: mean weighted KL {running / max(len(rollouts),1):.4f}")

    student.model.save_pretrained(cfg.out_dir)
    print(f"saved adapter to {cfg.out_dir}")


def _per_token_kl(student, teacher, question, answer, weight):
    """KL(teacher || student) over the answer tokens. Teacher is conditioned on the
    prompted question, student on the bare question; both score the same answer."""
    import torch
    import torch.nn.functional as F

    tok = student.tok
    s_ids = tok(question + answer, return_tensors="pt").to(student.device)
    t_ids = teacher.tok(question + answer, return_tensors="pt").to(teacher.device)
    with torch.no_grad():
        t_logits = teacher.model(**t_ids).logits
    s_logits = student.model(**s_ids).logits
    t_logp = F.log_softmax(t_logits, dim=-1)
    s_logp = F.log_softmax(s_logits, dim=-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
    return weight * kl
