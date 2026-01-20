# 🧠 Ego-Tree: Cognitive-Mnemonic Architecture for VTubers

A novel architecture for autonomous VTubers that challenges traditional RAG paradigms with a **Self-Evolving Memory Tree**.

## Core Innovations

### 1. 🎯 The Rubber Band Model
Personality with **stable anchors** and **elastic states**:
- `BasePersonality` (frozen) - Core traits that never change
- `CurrentState` (elastic) - Fluctuates with events, snaps back over time

### 2. 📚 The Accordion Memory
Dynamic memory that **expands** for recent events and **contracts** for old ones:
- `RawEventNode` (10 max) → Summarized into `SummaryNode`
- `SummaryNode` (5 max) → Archived to `IndexNode` + ChromaDB

### 3. ⚡ Dual-Stream Inference
**Latency masking** through parallel processing:
- **System 1** (<500ms): Fast reflex filler - "Hmm...", "Wait what?"
- **System 2** (2s+): Deep reflection with Intent-Driven HyDE retrieval

### 4. 🔀 Dual-Model Architecture (NEW)
**Separated Retriever and Speaker** for independent optimization:
- **Retriever (7B)**: Defense mechanism checks + HyDE query generation
- **Speaker (7B-72B)**: Reflex generation + Response synthesis

This separation allows upgrading the Speaker model without affecting retrieval.

### 5. 📋 The Agenda System
**Goal-Directed Behavior** that persists across context windows:
- `Current Goal`: The active objective driving immediate actions
- `Task Queue`: Multi-step planning with completion tracking
- `Aspirations`: Long-term background motivations

## Quick Start

```bash
# Install dependencies
pip install pydantic fastapi uvicorn aiohttp pytest pytest-asyncio
pip install unsloth transformers bitsandbytes accelerate peft

# Run tests
pytest tests/ -v

# Start server (uses default HuggingFace models)
python server.py
```

Open http://localhost:8000 for the dashboard.

## Environment Setup

The project uses HuggingFace models directly via `unsloth` and `transformers`.

```bash
# Optional: Set HuggingFace mirror (for faster downloads in China)
export HF_ENDPOINT=https://hf-mirror.com

# Optional: Set HuggingFace token (for gated models)
export HF_TOKEN=hf_xxxxx
```

Models will be automatically downloaded on first run. Default models:
- **Reflex**: `unsloth/Qwen3-0.6B-Instruct-bnb-4bit` (~0.5 GB)
- **Retriever**: `unsloth/Qwen3-8B-Instruct-bnb-4bit` (~5.5 GB)
- **Speaker**: `unsloth/Qwen3-8B-Instruct-bnb-4bit` (~5.5 GB)

## Dual-Model Training

Generate separate datasets for Retriever and Speaker:

```bash
# Generate Retriever dataset (defense checks + HyDE queries)
python training/data_gen.py --task retriever --output dataset_retriever.jsonl

# Generate Speaker dataset (reflex + response)
python training/data_gen.py --task speaker --output dataset_speaker.jsonl

# Train Retriever (8B, optimized for structured output)
python training/train.py \
  --model unsloth/Qwen3-8B-Instruct-bnb-4bit \
  --dataset training/dataset_retriever.jsonl \
  --output models/ego-tree-retriever-8b

# Train Speaker (can use larger model)
python training/train.py \
  --model unsloth/Qwen3-14B-Instruct-bnb-4bit \
  --dataset training/dataset_speaker.jsonl \
  --output models/ego-tree-speaker-14b
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Dashboard UI |
| `/chat` | POST | Chat with agent |
| `/event` | POST | Inject event |
| `/tree` | GET | Full tree state |
| `/psyche` | GET | Psychological state |
| `/saga` | GET | Memory nodes |
| `/tick` | POST | Recovery tick |
| `/ws` | WS | Real-time updates |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      User Input                          │
└─────────────────────────┬───────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          │                               │
          ▼                               ▼
    ┌───────────┐                   ┌───────────┐
    │MemListener│                   │  EgoCore  │
    └─────┬─────┘                   └─────┬─────┘
          │                               │
    ┌─────┴─────┐               ┌─────────┴─────────┐
    ▼           ▼               ▼                   ▼
┌───────┐ ┌─────────┐ ┌─────────┐    ┌───────────┐       ┌───────────┐
│Psyche │ │Accordion│ │ Agenda  │    │ Retriever │       │  Speaker  │
│Engine │ │Compress │ │ Manager │    │  (7B LLM) │       │(7B-72B)   │
└───────┘ └─────────┘ └─────────┘    └─────┬─────┘       └─────┬─────┘
    │           │           │              │                   │
    └─────┬─────┴───────────┘              ▼                   ▼
          │             ┌───────────┐       ┌───────────┐
          ▼             │Defense/HyDE│       │ Reflex +  │
    ┌───────────┐       └───────────┘       │ Response  │
    │MemoryTree │                           └───────────┘
    └───────────┘
```

## Project Structure

```
persona/
├── schema.py           # Core data structures
├── tree_manager.py     # Tree lifecycle
├── psych_engine.py     # Rubber band dynamics
├── mem_listener.py     # Accordion compression
├── ego_core.py         # Dual-stream + Dual-model inference
├── model_config.py     # Model configuration (NEW)
├── server.py           # FastAPI server
├── dashboard.html      # Visualization UI
├── prompts/            # LLM prompt templates
└── training/           # SFT pipeline
    ├── data_gen.py     # Training data synthesis (supports --task)
    └── train.py        # Unsloth fine-tuning
```

## Research Value

This architecture proves that:
1. **Narrative continuity** > Event fidelity for long-term agents
2. **Psychological authenticity** requires stable + elastic components
3. **Latency masking** eliminates awkward conversation pauses
4. **Intent-driven retrieval** beats query-driven RAG for emotional coherence
5. **Model separation** enables independent scaling of retrieval vs generation

---

*Built for the next generation of autonomous virtual streamers.*

