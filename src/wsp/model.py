"""Model access layer.

Thin wrapper over a Hugging Face causal LM so the rest of the code doesn't care
whether it is talking to a base model, a LoRA-adapted one, or a model with a
surgical weight edit applied. Keeps three things honest:

- names and shapes come from the loaded checkpoint, not hardcoded, so the same
  code runs on the 4B and the 9B without edits;
- the Qwen3.5 checkpoints carry a vision tower; for text-only work we skip those
  tensors when an edit enumerates parameters (filter_vision);
- an edit is applied as an overlay on top of the base weights, and we keep the
  base around so an edit can be reverted without reloading.

torch/transformers are imported lazily so the pure-python parts of the repo
(generation, grading) run with nothing installed.
"""

import os


def _lazy_imports():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return torch, AutoModelForCausalLM, AutoTokenizer


def filter_vision(named_params):
    """Drop vision-tower tensors from a parameter iterator (Qwen3.5 VL arch)."""
    for name, p in named_params:
        if "visual" in name or "vision" in name:
            continue
        yield name, p


class ModelHandle:
    def __init__(self, path, device=None, dtype="bfloat16"):
        torch, AutoModelForCausalLM, AutoTokenizer = _lazy_imports()
        self.path = path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=getattr(torch, dtype), trust_remote_code=True
        ).to(self.device)
        self.model.eval()

    def generate(self, prompt, max_new_tokens=512):
        torch, _, _ = _lazy_imports()
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def apply_overlay(self, overlay_dir):
        """Add a saved weight-edit overlay (name -> delta tensor) onto the base weights."""
        torch, _, _ = _lazy_imports()
        from safetensors.torch import load_file

        deltas = load_file(os.path.join(overlay_dir, "overlay.safetensors"))
        sd = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, delta in deltas.items():
                if name in sd:
                    sd[name].add_(delta.to(sd[name].device, sd[name].dtype))

    def save(self, out_dir):
        self.model.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)
