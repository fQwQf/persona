# Model Training (train.py)

使用 Unsloth 对 Qwen3 模型进行 LoRA 微调。

> **提示**: `Qwen/Qwen3-XB` 系列模型原生具备通用的对话能力。本微调脚本的作用是将其从“通用对话者”转变为“Ego-Tree 专用专家”，进一步强化其在心理防御检测、角色扮演和逻辑检索（HyDE）方面的表现。

## Quick Start

```bash
# 微调 Speaker 模型 (强化角色嗓音和对话质量)
python training/train.py \
  --dataset training/dataset_speaker.jsonl \
  --model Qwen/Qwen3-8B \
  --output models/ego-speaker-8b

# RTX 4060 推荐 (使用 4B 规格)
python training/train.py \
  --dataset training/dataset_speaker.jsonl \
  --model Qwen/Qwen3-4B \
  --output models/ego-speaker-4b
```

## Unsloth 4-bit 自动量化

即使指定全精度模型 ID（如 `Qwen/Qwen3-8B`），Unsloth 也会在加载时自动进行 4-bit 量化 (`load_in_4bit=True`)，这使得 8GB 显卡的机器也能运行原本巨大的模型。

显存占用参考 (4-bit)：
- Qwen3-4B: ~2.8 GB
- Qwen3-8B: ~5.5 GB
