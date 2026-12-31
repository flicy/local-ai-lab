# Local AI Lab

[中文指南](README.zh-CN.md) · [Lab notebook](https://flicy.github.io/ccgrowth/local-ai-lab/) · [Experiment 01](docs/experiment.md) · [12-week plan](docs/roadmap.md) · [Research & exercises (中文)](docs/reading.md) · [Day 01 · Six diagnostic cases](docs/field-test.md) · [Day 02 · Chat templates](docs/chat-template.md) · [Day 03 · Grading](docs/grading.md) · [Weight audit](docs/weights.md)

Can a small language model route a technical question to the right shelf? This Apple Silicon experiment compares two checkpoints on a synthetic Chinese routing task. Each prompt asks for one of four labels. We count exact matches after trimming whitespace.

| Model | Valid output | Correct | Median latency |
| --- | ---: | ---: | ---: |
| MiniCPM5-1B | 8/32 | 3/32 | 229.50 ms |
| Qwen2.5-0.5B-Instruct | 28/32 | 16/32 | 52.45 ms |
| Qwen + LoRA, step 96 | 32/32 | 23/32 | 62.20 ms |

Ten answers improved and three regressed. The adapter also reduced an open-ended answer to a single label. The local assistant therefore uses the adapter only for routing and checks a base-model excerpt against the source card. These small, prompt-sensitive results cannot rank general model quality.

## Practice without replacing the first run

With the local Qwen model and pinned dependencies ready, run `python scripts/practice_lora.py --steps 8`. Each invocation gets its own output directory. The [walkthrough](docs/lora-practice.md) separates pre-update validation from evaluating the saved adapter. After 96 updates, the reloaded adapter scored 0.156292 validation loss on 16 examples.

## Reproduce

Use Python 3.12 on a Metal-capable Mac. Run in a fresh clone to avoid replacing earlier outputs. Check model licenses before downloading about 3.2 GB from ModelScope.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python synthetic.py
python lab.py qwen
python lab.py minicpm
mlx_lm.lora --config training/lora.yaml
python lab.py lora
python scripts/verify.py
RUN_MLX=1 python -m unittest -v
python assistant.py
~~~

Visit http://127.0.0.1:8721/ locally. The assistant reads eleven bundled Chinese study cards. No query history is stored. Use Ctrl+C to stop. To inspect saved results without a GPU or downloads, run python3 scripts/verify.py in a fresh clone.

[Raw predictions and logs](results/) · [Configuration](training/lora.yaml) · [Source cards](resources/notes.json) · [File checksums](resources/models.json)

Original code and synthetic data are MIT licensed. Model licenses remain separate. See [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [MiniCPM](https://huggingface.co/openbmb/MiniCPM5-1B). Model weights and private material are excluded.
