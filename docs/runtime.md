# Runtime Configuration (server.py)

配置 Ego-Tree 运行时服务的模型和 LoRA 适配器。

## Quick Start

```bash
# 使用默认配置启动
python server.py

# 使用自定义配置文件
python server.py --config my_config.json
```

---

## 配置文件 (config.json)

```json
{
  "reflex": {
    "model_name": "Qwen/Qwen3-0.6B",
    "max_tokens": 100
  },
  "retriever": {
    "model_name": "Qwen/Qwen3-8B",
    "max_tokens": 500,
    "lora_path": null
  },
  "speaker": {
    "model_name": "Qwen/Qwen3-8B",
    "max_tokens": 1000,
    "lora_path": null
  }
}
```

> **Note**: Qwen3 系列模型（如 `Qwen/Qwen3-4B`）原生支持对话能力，无需额外下载 Instruct 后缀版本即可正常运行基础逻辑。为了获得最佳性能，建议进行定制化 LoRA 微调并配置 `lora_path`。

---

## 环境变量

```bash
export EGO_REFLEX_MODEL="Qwen/Qwen3-0.6B"
export EGO_RETRIEVER_MODEL="Qwen/Qwen3-8B"
export EGO_SPEAKER_MODEL="Qwen/Qwen3-8B"
```

---

## 显存优化 (Unsloth)

系统会自动使用 `unsloth` 的 `load_in_4bit=True` 功能。即使是全精度模型 ID，加载时也会自动量化为 4-bit，大幅降低显存占用。

## 模型规格参考

| 模型 ID | 显存 (4-bit) | 描述 |
|---------|--------------|------|
| `Qwen/Qwen3-0.6B` | ~0.5 GB | 极速 Reflex |
| `Qwen/Qwen3-1.7B` | ~1.5 GB | 轻量高效 |
| `Qwen/Qwen3-4B` | ~2.8 GB | **RTX 4060 推荐** |
| `Qwen/Qwen3-8B` | ~5.5 GB | 标准推荐 |
