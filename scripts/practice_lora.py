"""Run an isolated lesson or evaluate saved checkpoints on validation data only.

Intended for this lab's pinned MLX LM and the synthetic Qwen exercise.
"""
import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "{:07d}_adapters.safetensors"


def checksum(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def new_directory(base, tag):
    parent = base / "experiments"
    if parent.is_symlink():
        raise ValueError("Use a local experiments directory")
    parent.mkdir(exist_ok=True)
    if shutil.disk_usage(parent).free < 150 * 1024**2:
        raise OSError("Please keep 150 MiB free for this LoRA lesson.")
    prefix = datetime.now().strftime(f"practice-{tag}-%Y%m%d-%H%M%S-")
    return Path(mkdtemp(prefix=prefix, dir=parent))


def samples(base):
    groups = []
    queries = set()
    for split, count in (("train", 192), ("valid", 16)):
        data = (base / "datasets" / (split + ".jsonl")).read_text(encoding="utf-8")
        group = [json.loads(line) for line in data.splitlines()]
        if len(group) != count:
            raise ValueError(f"{split}: expected {count} lab records")
        for item in group:
            msgs = item["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise ValueError("Expected three messages")
            q = msgs[1]["content"].strip()
            if not q or q in queries or msgs[2]["content"] not in ("部署", "检索", "微调", "评测"):
                raise ValueError("Invalid or duplicate lab record")
            queries.add(q)
        groups.append(group)
    return groups


class Recorder:
    def __init__(self, target):
        self.rows = []
        self.target = target

    def add(self, **row):
        encoded = json.dumps(row, allow_nan=False)
        with self.target.open("a", encoding="utf-8") as f:
            print(encoded, file=f)
        self.rows.append(row)

    def on_val_loss_report(self, info):
        # mlx-lm 0.32.2 reports completed updates here, not the CLI's next label.
        updates = int(info["iteration"])
        self.add(kind="validation", updates=updates, display=updates + 1,
                 loss=float(info["val_loss"]))

    def on_train_loss_report(self, info):
        self.add(kind="training", updates=int(info["iteration"]),
                 loss=float(info["train_loss"]), peak_gb=float(info["peak_memory"]))


def inspect_weights(folder, step):
    from safetensors.numpy import load_file
    import numpy as np
    path = folder / CHECKPOINT.format(step)
    tensors = load_file(str(path))
    if not tensors or not all(np.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Missing or nonfinite adapter weights")
    return dict(updates=step, tensors=len(tensors),
                parameters=sum(a.size for a in tensors.values()), sha256=checksum(path))


def score_saved(model_dir, folder, step, valid, output_dir):
    from mlx_lm import load
    from mlx_lm.tuner.datasets import CacheDataset, create_dataset
    from mlx_lm.tuner.trainer import evaluate
    settings = json.loads((folder / "adapter_config.json").read_text())
    if not settings.get("mask_prompt") or settings.get("grad_accumulation_steps", 1) != 1:
        raise ValueError("Expected masked prompts and one optimizer update per batch")
    if settings["batch_size"] != 4 or settings["max_seq_length"] != 256:
        raise ValueError("Expected the lab's 4 x 256 configuration")
    row = inspect_weights(folder, step)
    # load() expects a fixed name. Never rename or modify an existing checkpoint.
    with TemporaryDirectory(dir=output_dir) as temp:
        copy = Path(temp)
        shutil.copyfile(folder / "adapter_config.json", copy / "adapter_config.json")
        shutil.copyfile(folder / CHECKPOINT.format(step), copy / "adapters.safetensors")
        model, tok = load(str(model_dir), adapter_path=str(copy))
        data = create_dataset(valid, tok, SimpleNamespace(**settings))
        value = evaluate(model, CacheDataset(data), batch_size=4, num_batches=4, max_seq_length=256)
        if not math.isfinite(value):
            raise ValueError("Nonfinite validation loss")
        return dict(row, validation_loss=value)


def practice(steps, audit=False):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    if version("mlx-lm") != "0.32.2":
        raise RuntimeError("Use the mlx-lm version pinned in requirements.txt.")
    import yaml
    import numpy as np
    from mlx_lm import load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import create_dataset

    model_dir = ROOT / "models/qwen"
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Prepare the local Qwen model first. See README.zh-CN.md.")
    train, valid = samples(ROOT)
    cfg = yaml.safe_load((ROOT / "training/lora.yaml").read_text())
    ref = ROOT / "adapters"
    saved = [48, 96] if audit or steps == 96 else [8]
    if audit and not (ref / CHECKPOINT.format(48)).is_file():
        raise FileNotFoundError("--audit needs the existing 48 and 96 checkpoints.")
    out = new_directory(ROOT, "audit" if audit else str(steps))
    print("本次实验目录", out, flush=True)
    folder = ref if audit else out / "adapters"
    log = Recorder(out / "events.jsonl")
    if not audit:
        args = SimpleNamespace(**{
            **CONFIG_DEFAULTS, **cfg,
            "model": str(model_dir), "data": str(ROOT / "datasets"),
            "train": True, "test": False, "adapter_path": str(folder),
            "iters": steps, "save_every": 8 if steps == 8 else 48,
            "grad_accumulation_steps": 1, "mask_prompt": True, "resume_adapter_file": None,
            "trust_remote_code": False, "report_to": None, "fine_tune_type": "lora",
        })
        np.random.seed(args.seed)
        model, tok = load(str(model_dir))
        train_model(args, model, create_dataset(train, tok, args),
                    create_dataset(valid, tok, args), training_callback=log)
        del model, tok
        marks = [r["updates"] for r in log.rows if r["kind"] == "validation"]
        if marks != ([0, 7] if steps == 8 else [0, 15, 31, 47, 63, 79, 95]):
            raise RuntimeError("Unexpected validation schedule, inspect events.jsonl")
    if checksum(folder / "adapters.safetensors") != checksum(folder / CHECKPOINT.format(saved[-1])):
        raise ValueError("Final weights differ from the last numbered checkpoint")
    scores = [score_saved(model_dir, folder, step, valid, out) for step in saved]
    report = dict(mode="audit" if audit else "practice", mlx_lm=version("mlx-lm"),
                  mlx=version("mlx"), validation_examples=len(valid),
                  train_file=checksum(ROOT / "datasets/train.jsonl"),
                  valid_file=checksum(ROOT / "datasets/valid.jsonl"),
                  events=log.rows, checkpoints=scores)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for r in scores:
        print(f"重载 {r['updates']} 次更新后的文件，验证损失 {r['validation_loss']:.6f}，"
              f"{r['tensors']} 个张量，{r['parameters']:,} 个参数。")
    print("结果保存在", out / "report.json")
    print("没有读取测试集。验证损失和分类命中率要分开记录。")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steps", type=int, choices=[8, 96], help="train a fresh adapter, default 8")
    group.add_argument("--audit", action="store_true", help="read existing 48 and 96 files only")
    args = parser.parse_args()
    practice(args.steps or 8, args.audit)
