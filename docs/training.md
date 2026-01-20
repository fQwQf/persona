# 模型微调与使用指南 (Training & Usage)

Ego-Tree 采用 **双模型架构 (Dual-Model Architecture)**，需要分别微调 **Speaker** (讲话者) 和 **Retriever** (检索者) 模型以达到最佳效果。

此指南涵盖从数据生成到模型部署的全流程。

## 1. 数据生成 (Data Generation)

使用 `training/data_gen.py` 生成专用训练数据。推荐分别生成两个任务的数据集。

```bash
# 1. 生成 Speaker 数据集
# 用于训练模型模仿角色的语气、口癖和内心独白
python training/data_gen.py --task speaker --output training/dataset_speaker.jsonl

# 2. 生成 Retriever 数据集
# 用于训练模型进行心理防御机制判断和 HyDE 假设性回忆生成
python training/data_gen.py --task retriever --output training/dataset_retriever.jsonl
```

> **提示**: 默认使用 Mock 教师模型生成测试数据。如需高质量数据，由于 DeepSeek 等 API 服务不稳定，建议自行配置稳定可用的 Teacher 模型。

## 2. 模型微调 (Fine-tuning)

使用 `training/train.py` 进行 LoRA 微调。脚本会自动处理 4-bit 量化，显存占用极低。

### 微调 Speaker 模型
目标：强化角色扮演能力，使其说话像设定的角色。
```bash
python training/train.py \
  --model Qwen/Qwen3-8B \
  --dataset training/dataset_speaker.jsonl \
  --output models/ego-speaker-8b
```

### 微调 Retriever 模型
目标：强化逻辑判断能力，使其能准确识别心理状态并检索相关记忆。
```bash
python training/train.py \
  --model Qwen/Qwen3-8B \
  --dataset training/dataset_retriever.jsonl \
  --output models/ego-retriever-8b
```

> **显存说明**:
> - 4B 模型需要 ~3GB 显存 (推荐 RTX 4060)
> - 8B 模型需要 ~6GB 显存

## 3. 使用微调模型 (Model Usage)

完成训练后，您有两种方式在 `config.json` 中配置并加载模型。

### 方式 A: 加载 LoRA 适配器 (推荐)
保留基础模型 (Base Model)，启动时挂载 LoRA 权重。优点是节省磁盘空间，且切换 Adapter 方便。

**修改 `config.json`**:
```json
{
  "retriever": {
    "model_name": "Qwen/Qwen3-8B",
    "lora_path": "models/ego-retriever-8b/lora"
  },
  "speaker": {
    "model_name": "Qwen/Qwen3-8B",
    "lora_path": "models/ego-speaker-8b/lora"
  }
}
```

### 方式 B: 使用合并后的模型 (Merged)
训练脚本会在 `models/xxx/merged` 目录下保存合并后的全量模型。您可以将其作为独立模型加载。

**修改 `config.json`**:
```json
{
  "retriever": {
    "model_name": "models/ego-retriever-8b/merged",
    "lora_path": null
  },
  "speaker": {
    "model_name": "models/ego-speaker-8b/merged",
    "lora_path": null
  }
}
```

## 4. 验证部署
启动服务器：
```bash
python server.py
```
查看终端日志，确认出现 `Loading LoRA adapters...` 或加载了自定义路径的模型，即表示微调生效。
