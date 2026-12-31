"""Rescore the saved assistant outputs, or run Qwen in a fresh local folder."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .compare_routes import LABELS
else:
    from compare_routes import LABELS

ROOT = Path(__file__).resolve().parents[1]
ALIAS = {"向量查找": "检索"}


def grade(rows):
    seen = set()
    tally = {"total": 0, "valid": 0, "strict": 0, "routed": 0, "changed": []}
    for i, row in enumerate(rows, 1):
        query, gold, raw = (row[k] for k in ("query", "label", "output"))
        if not isinstance(query, str) or not query.strip() or query in seen:
            raise ValueError(f"Missing or duplicate question #{i}")
        if gold not in LABELS or not isinstance(raw, str):
            raise ValueError(f"Invalid label or output #{i}")
        seen.add(query)
        answer = raw.strip()
        routed = ALIAS.get(answer, answer)
        tally["total"] += 1
        tally["valid"] += answer in LABELS
        tally["strict"] += answer == gold
        tally["routed"] += routed == gold
        if routed != answer:
            tally["changed"].append(i)
    if not seen:
        raise ValueError("No cases")
    return tally


def rerun():
    weights = ROOT / "models/qwen"
    if not (weights / "config.json").is_file():
        raise SystemExit("Missing models/qwen. Run without --rerun for the saved example.")
    parent = ROOT / "experiments"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="practice-qwen-", dir=parent))
    print(f"独立副本 {folder.relative_to(ROOT)}", flush=True)
    for child in ("models", "datasets", "results"):
        (folder / child).mkdir()
    (folder / "models/qwen").symlink_to(weights.resolve(), target_is_directory=True)
    for name in ("lab.py", "datasets/test.jsonl"):
        shutil.copyfile(ROOT / name, folder / name)
    subprocess.run(
        [sys.executable, "-B", "lab.py", "qwen"], cwd=folder, check=True,
        env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    )
    return folder / "results/qwen.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, default=ROOT / "results/qwen.json")
    source.add_argument("--rerun", action="store_true", help="Run local MLX Qwen in a new directory")
    args = parser.parse_args()
    path = rerun() if args.rerun else args.input
    rows = json.loads(path.read_text(encoding="utf-8"))["cases"]
    score = grade(rows)
    n = score["total"]
    valid, strict = score["valid"], score["strict"]
    print(f"格式合规 {valid}/{n}　严格答对 {strict}/{n}　选错栏 {valid-strict}　格式不符 {n-valid}")
    print(f"加别名后归对 {score['routed']}/{n}　别名影响的题号 {score['changed']}")
    for i, row in enumerate(rows, 1):
        if row["output"].strip() not in LABELS:
            print(f"#{i} {row['query']}　参考 {row['label']}　原答 {row['output']!r}")


if __name__ == "__main__":
    main()
