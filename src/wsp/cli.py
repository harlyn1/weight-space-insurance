"""Command line entry points.

  python -m wsp generate     build the demo question set from the forms
  python -m wsp grade-demo   grade the bundled sample answers (no model needed)
  python -m wsp eval         run a model over a question set and grade it
  python -m wsp train-sdpo   self-distill from the context-prompted teacher
  python -m wsp train-lora   rejection-SFT LoRA (facts or abstain)

generate and grade-demo run with nothing but the standard library, so you can
see the loop without a GPU. The rest need torch/transformers (+ peft) and a
model path.
"""

import argparse
import json
from pathlib import Path


def _cmd_generate(args):
    from . import generate

    generate.main(args.forms, args.out, seed=args.seed)


def _cmd_grade_demo(args):
    from . import grade

    items = [json.loads(l) for l in Path(args.items).read_text().splitlines() if l.strip()]
    answers = json.loads(Path(args.answers).read_text())
    report = grade.grade_set(items, answers)
    from .evaluate import pretty

    print(pretty(report))


def _cmd_eval(args):
    from .evaluate import run, pretty

    report, answers = run(args.items, args.model, config=args.config, forms_path=args.forms, max_new=args.max_new)
    print(pretty(report))
    if args.save:
        Path(args.save).write_text(json.dumps({"report": report, "answers": answers}, indent=2))


def _cmd_train_sdpo(args):
    from .sdpo import SDPOConfig, train

    cfg = SDPOConfig(teacher_path=args.teacher, student_path=args.student, out_dir=args.out,
                     epochs=args.epochs, fail_weight=args.fail_weight)
    train(cfg, args.items, args.forms)


def _cmd_train_lora(args):
    from .lora_sft import LoRAConfig, train

    cfg = LoRAConfig(model_path=args.model, out_dir=args.out, variant=args.variant, epochs=args.epochs)
    train(cfg, args.items, args.forms)


def main(argv=None):
    p = argparse.ArgumentParser(prog="wsp")
    sub = p.add_subparsers(required=True)

    g = sub.add_parser("generate")
    g.add_argument("--forms", default="data/demo/forms.json")
    g.add_argument("--out", default="data/demo/sample_qa.jsonl")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=_cmd_generate)

    gd = sub.add_parser("grade-demo")
    gd.add_argument("--items", default="data/demo/sample_qa.jsonl")
    gd.add_argument("--answers", default="data/demo/sample_answers.json")
    gd.set_defaults(func=_cmd_grade_demo)

    e = sub.add_parser("eval")
    e.add_argument("--items", default="data/demo/sample_qa.jsonl")
    e.add_argument("--model", required=True)
    e.add_argument("--config", default="base", choices=["base", "context", "adapter", "merged"])
    e.add_argument("--forms", default="data/demo/forms.json")
    e.add_argument("--max-new", dest="max_new", type=int, default=512)
    e.add_argument("--save")
    e.set_defaults(func=_cmd_eval)

    s = sub.add_parser("train-sdpo")
    s.add_argument("--teacher", required=True)
    s.add_argument("--student", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--items", default="data/demo/sample_qa.jsonl")
    s.add_argument("--forms", default="data/demo/forms.json")
    s.add_argument("--epochs", type=int, default=4)
    s.add_argument("--fail-weight", dest="fail_weight", type=float, default=2.0)
    s.set_defaults(func=_cmd_train_sdpo)

    l = sub.add_parser("train-lora")
    l.add_argument("--model", required=True)
    l.add_argument("--out", required=True)
    l.add_argument("--variant", default="facts", choices=["facts", "abstain"])
    l.add_argument("--items", default="data/demo/sample_qa.jsonl")
    l.add_argument("--forms", default="data/demo/forms.json")
    l.add_argument("--epochs", type=int, default=3)
    l.set_defaults(func=_cmd_train_lora)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
