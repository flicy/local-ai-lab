"""Inspect the six public diagnostic prompts without changing lab measurements."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import chat, get_model, run, RULE, ROOT

CASES = [
    ("离线启动时报缺 tokenizer 配置，先核对哪些配套文件？", "部署"),
    ("换了分词器后，如何比较相同考题上的正确率？", "评测"),
    ("改了模型目录后，启动工具为什么仍在旧目录找分片？", "部署"),
    ("如何让基座权重保持不变，只更新低秩矩阵？", "微调"),
    ("笔记已经放进库里了，搜标题却没有结果，该查哪里？", "检索"),
    ("如何排查验证题与示例库中存在改写重复？", "评测"),
]
HINT = "先看用户想解决什么。程序还没有启动时，先检查运行环境。"


def variants(question):
    standard = chat(question)
    user = standard[1]
    return {
        "standard": standard,
        "hint": [{"role": "system", "content": RULE + HINT}, user],
        "moved": [{"role": "system", "content": ""},
                  {"role": "user", "content": RULE + "\n" + question}],
        "omitted": [user],
    }


def trace(tok, msgs):
    args = dict(add_generation_prompt=True, enable_thinking=False)
    text = tok.apply_chat_template(msgs, tokenize=False, **args)
    ids = list(tok.encode(text, add_special_tokens=False))
    direct = tok.apply_chat_template(msgs, tokenize=True, **args)
    if hasattr(direct, "keys"):
        direct = direct["input_ids"]
    if ids != list(direct):
        raise ValueError("Two encoding paths disagree. Check tokenizer settings.")
    return dict(rendered=text, input_tokens=len(ids), ids=ids,
                add_special_changes_ids=ids != list(tok.encode(text, add_special_tokens=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tokens", "qwen", "lora", "both"], default="tokens")
    ap.add_argument("--case", type=int, choices=range(1, len(CASES) + 1))
    args = ap.parse_args()
    models = ["qwen", "lora"] if args.model == "both" else [args.model]
    records = {}
    for name in models:
        if name == "tokens":
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(ROOT / "models/qwen"), local_files_only=True)
        else:
            model, tok = get_model(name)
        for number, (q, answer) in enumerate(CASES, 1):
            if args.case and args.case != number:
                continue
            raw = list(tok.encode(q, add_special_tokens=False))
            for key, msgs in variants(q).items():
                record = dict(case=number, question=q, expected=answer, chars=len(q),
                              bare_ids=raw, condition=key, **trace(tok, msgs))
                row = records.setdefault((number, key), {**record, "outputs": {}})
                if any(row[k] != v for k, v in record.items()):
                    raise ValueError("Inputs differ between checkpoints")
                if name != "tokens":
                    result = run(model, tok, msgs, cap=10)
                    row["outputs"][name] = dict(text=result["output"], tokens=result["tokens"])
        if name != "tokens":
            del model
    for row in records.values():
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
