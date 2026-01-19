# Training Data Generation (data_gen.py)

生成 SFT（监督微调）训练数据，用于训练 Retriever 和 Speaker 模型。

## Quick Start

```bash
# 使用 Mock（测试模式，无需 API Key）
python training/data_gen.py --task speaker --speaker-samples 100

# 使用 Gemini API
python training/data_gen.py --task speaker \
  --provider gemini \
  --api-key AIzaSy... \
  --model gemini-2.0-flash

# 使用 OpenAI/DeepSeek API
python training/data_gen.py --task speaker \
  --provider openai \
  --api-key sk-xxx \
  --model gpt-4o
```

---

## CLI 参数说明

### 任务选择

| 参数 | 值 | 说明 |
|------|-----|------|
| `--task` | `all` | 生成 Listener + Speaker 混合数据集（旧版） |
| | `retriever` | 生成 Retriever 专用数据集（防御检测 + HyDE） |
| | `speaker` | 生成 Speaker 专用数据集（reflex + response） |

### Provider 配置

| 参数 | 必填 | 说明 |
|------|------|------|
| `--provider` | 否 | API 提供商：`mock`（默认）/ `openai` / `gemini` |
| `--api-key` | 是* | API Key（使用 openai/gemini 时必填） |
| `--model` | 否 | 模型名称（默认随 provider 变化） |
| `--base-url` | 否 | 自定义 API URL（仅 openai 模式） |

### 样本数量

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--speaker-samples` | 500 | Speaker 样本数量 |
| `--defense-samples` | 300 | 防御检测样本数量（retriever） |
| `--hyde-samples` | 200 | HyDE 查询样本数量（retriever） |
| `--listener-samples` | 500 | Listener 样本数量（all 模式） |
| `--batch-size` | 10 | 并行生成批次大小 |

### 语言分布

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lang-zh` | 70 | 中文样本百分比 |
| `--lang-en` | 20 | 英文样本百分比 |
| `--lang-other` | 10 | 其他语言百分比（日/法/俄/韩） |

---

## Provider 详解

### Mock（测试模式）

无需 API Key，使用预设模板生成数据。**仅用于测试流程**，不适合实际训练。

```bash
python training/data_gen.py --task speaker
```

### OpenAI / DeepSeek

支持所有 OpenAI 兼容 API（GPT-4o、DeepSeek、Moonshot 等）。

```bash
# OpenAI
python training/data_gen.py --provider openai \
  --api-key sk-xxx \
  --model gpt-4o

# DeepSeek
python training/data_gen.py --provider openai \
  --api-key sk-xxx \
  --base-url https://api.deepseek.com/v1 \
  --model deepseek-chat

# Moonshot (Kimi)
python training/data_gen.py --provider openai \
  --api-key sk-xxx \
  --base-url https://api.moonshot.cn/v1 \
  --model moonshot-v1-128k
```

### Gemini

使用 Google Gemini API。

```bash
python training/data_gen.py --provider gemini \
  --api-key AIzaSy... \
  --model gemini-2.0-flash
```

**支持的模型**: `gemini-2.0-flash`, `gemini-1.5-pro`, `gemini-1.5-flash`

**获取 API Key**: https://aistudio.google.com/apikey

---

## 输出格式

### Speaker 样本 (`dataset_speaker.jsonl`)

```json
{
  "task": "speaker",
  "instruction": "Generate response for VTuber...",
  "input": "[12:34] StreamerName defeated boss...",
  "output": "{\"reflex\": \"哇！\", \"response\": \"太棒了！\", ...}",
  "_lang": "zh"
}
```

### Retriever 样本 (`dataset_retriever.jsonl`)

```json
{
  "task": "retriever_defense",
  "instruction": "Analyze defense mechanism...",
  "input": "Event: ..., State: ...",
  "output": "{\"should_activate\": true, \"mechanism\": \"RATIONALIZATION\", ...}",
  "_lang": "zh"
}
```

---

## 完整示例

```bash
# 生成 1000 个 Speaker 样本，使用 Gemini，80% 中文
python training/data_gen.py \
  --task speaker \
  --speaker-samples 1000 \
  --provider gemini \
  --api-key AIzaSy... \
  --model gemini-2.0-flash \
  --lang-zh 80 \
  --lang-en 15 \
  --lang-other 5 \
  --output training/dataset_speaker_zh.jsonl
```
