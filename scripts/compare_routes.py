"""Compare two saved routing runs, using only the Python standard library."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"部署", "检索", "微调", "评测"}
STATES = ("正确", "错栏", "格式不合规")


def load_cases(path):
    cases = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        query, label, output = row["query"], row["label"], row["output"].strip()
        if query in cases or label not in LABELS:
            raise ValueError(f"Duplicate question or invalid reference label in {path.name}")
        state = STATES[0] if output == label else STATES[1] if output in LABELS else STATES[2]
        cases[query] = (label, state)
    if not cases:
        raise ValueError("Empty question set")
    return cases


def compare(before, after):
    a, b = map(load_cases, (before, after))
    if a.keys() != b.keys() or any(a[q][0] != b[q][0] for q in a):
        raise ValueError("Both runs must use identical questions and reference labels")
    return Counter((a[q][1], b[q][1]) for q in a)


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or [
        ROOT / "results/qwen.json", ROOT / "results/lora.json"
    ]
    if len(paths) != 2:
        sys.exit("Usage: python scripts/compare_routes.py [before.json after.json]")
    counts = compare(*paths)
    print(f"{paths[0].name} → {paths[1].name}  (n={counts.total()})")
    print("| 前 / 后 | " + " | ".join(STATES) + " |")
    print("|---|---:|---:|---:|")
    for start in STATES:
        print("|", start, "|", " | ".join(str(counts[start, end]) for end in STATES), "|")
