"""Audit this lab's BF16 checkpoints using only JSON and safetensors headers."""
import json
import math
from collections import Counter
from pathlib import Path


def group(name):
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return "tables"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    if "norm.weight" in name:
        return "norm"
    raise ValueError(f"Unclassified tensor: {name}")


def inspect(folder):
    cfg = json.loads((folder / "config.json").read_text())
    groups, names, tables = Counter(), set(), []
    size = headers = 0
    for path in sorted(folder.glob("*.safetensors")):
        file_size = path.stat().st_size
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= min(100_000_000, file_size - 8):
                raise ValueError("Invalid safetensors header length")
            index = json.loads(f.read(n))
        index.pop("__metadata__", None)
        end = 0
        for name, rec in sorted(index.items(), key=lambda x: x[1]["data_offsets"][0]):
            if name in names or rec["dtype"] != "BF16":
                raise ValueError(f"Duplicate tensor or unsupported precision: {name}")
            names.add(name)
            elements = math.prod(rec["shape"])
            if rec["data_offsets"] != [end, end + elements * 2]:
                raise ValueError(f"Unexpected data range: {name}")
            end += elements * 2
            groups[group(name)] += elements
            if group(name) == "tables":
                tables.append([name, rec["shape"]])
        if end + 8 + n != file_size:
            raise ValueError(f"File length mismatch: {path.name}")
        size += file_size
        headers += n + 8
    if set(groups) != {"mlp", "norm", "tables", "attention"}:
        raise ValueError("Expected all four tensor groups. Check the downloaded files.")
    if len(tables) != (1 if cfg["tie_word_embeddings"] else 2):
        raise ValueError("Unexpected embedding or projection table count")
    return dict(model=folder.name, layers=cfg["num_hidden_layers"], width=cfg["hidden_size"],
                config_dtype=cfg.get("torch_dtype", cfg.get("dtype")), tied=cfg["tie_word_embeddings"],
                elements_by_dtype={"BF16": sum(groups.values())}, file_bytes=size,
                embeddings=sorted(tables), groups=dict(sorted(groups.items())), header_bytes=headers)


if __name__ == "__main__":
    for key in ("qwen", "minicpm"):
        print(json.dumps(inspect(Path("models") / key), ensure_ascii=False))
