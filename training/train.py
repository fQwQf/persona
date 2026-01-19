"""
SFT Training Script: Fine-tune Qwen3-8B using Unsloth.

Research Note: This script fine-tunes a 7B model to handle the specialized
psychological dynamics of Ego-Tree. The key training targets are:

1. LISTENER TASK: Learn to classify event impact with correct JSON structure
2. SPEAKER TASK: Learn to generate coherent internal monologue + response

By using LoRA (Low-Rank Adaptation), we achieve efficient training while
preserving the base model's general capabilities. The specialized fine-tuned
model can then outperform much larger generic models on our specific task.

Requirements:
    pip install unsloth transformers datasets peft accelerate bitsandbytes
"""

from __future__ import annotations
import json
import argparse
from pathlib import Path
from typing import Optional


def main():
    parser = argparse.ArgumentParser(description="Fine-tune model using Unsloth")
    parser.add_argument("--dataset", default="training/dataset_sft.jsonl", help="Training data")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base model")
    parser.add_argument("--output", default="models/ego-tree-8b", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--dry-run", action="store_true", help="Check setup without training")
    args = parser.parse_args()

    
    if args.dry_run:
        print("=== DRY RUN MODE ===")
        print(f"Model: {args.model}")
        print(f"Dataset: {args.dataset}")
        print(f"Output: {args.output}")
        print(f"LoRA config: r={args.lora_r}, alpha={args.lora_alpha}")
        
        # Check dataset
        dataset_path = Path(args.dataset)
        if dataset_path.exists():
            with open(dataset_path) as f:
                lines = f.readlines()
            print(f"Dataset samples: {len(lines)}")
            if lines:
                sample = json.loads(lines[0])
                print(f"Sample keys: {list(sample.keys())}")
        else:
            print(f"Dataset not found: {dataset_path}")
        
        print("\nDry run complete. Use without --dry-run to train.")
        return
    
    # Import Unsloth (deferred to avoid import errors in dry run)
    try:
        from unsloth import FastLanguageModel
        from unsloth import is_bfloat16_supported
    except ImportError:
        print("ERROR: Unsloth not installed. Install with:")
        print("  pip install unsloth")
        return
    
    try:
        from datasets import Dataset
        from transformers import TrainingArguments
        from trl import SFTTrainer
    except ImportError:
        print("ERROR: Missing dependencies. Install with:")
        print("  pip install datasets transformers trl")
        return
    
    # ==========================================================================
    # LOAD MODEL
    # ==========================================================================
    
    print(f"Loading model: {args.model}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=True,  # Efficient loading
    )
    
    # ==========================================================================
    # CONFIGURE LORA
    # ==========================================================================
    
    print(f"Configuring LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,  # Optimized for Unsloth
        bias="none",
        use_gradient_checkpointing="unsloth",  # Memory efficient
        random_state=42,
    )
    
    # ==========================================================================
    # LOAD AND FORMAT DATASET
    # ==========================================================================
    
    print(f"Loading dataset: {args.dataset}")
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
        print("Generate it first with: python training/data_gen.py")
        return
    
    # Load JSONL
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    
    print(f"Loaded {len(samples)} samples")
    
    # Format for training
    # Research Note: We use a chat template that clearly separates
    # instruction, input, and expected output. This helps the model
    # learn the structure we need for both listener and speaker tasks.
    
    def format_sample(sample: dict) -> str:
        """Convert sample to training text."""
        task = sample.get("task", "unknown")
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output = sample.get("output", "")
        
        # Use ChatML format for Qwen
        formatted = f"""<|im_start|>system
You are an AI assistant for a VTuber's cognitive system. Task: {task}
<|im_end|>
<|im_start|>user
{instruction}

Input:
{input_text}
<|im_end|>
<|im_start|>assistant
{output}
<|im_end|>"""
        return formatted
    
    formatted_samples = [{"text": format_sample(s)} for s in samples]
    dataset = Dataset.from_list(formatted_samples)
    
    print(f"Formatted dataset with {len(dataset)} examples")
    
    # ==========================================================================
    # TRAINING CONFIGURATION
    # ==========================================================================
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        learning_rate=args.learning_rate,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
    )
    
    # ==========================================================================
    # TRAIN
    # ==========================================================================
    
    print("Starting training...")
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=training_args,
    )
    
    # Train!
    trainer.train()
    
    # ==========================================================================
    # SAVE MODEL
    # ==========================================================================
    
    print(f"Saving model to {args.output}")
    
    # Save LoRA weights
    model.save_pretrained(str(output_dir / "lora"))
    tokenizer.save_pretrained(str(output_dir / "lora"))
    
    # Optionally merge and save full model
    print("Merging LoRA weights for full model export...")
    model.save_pretrained_merged(
        str(output_dir / "merged"),
        tokenizer,
        save_method="merged_16bit",
    )
    
    print("\n=== Training complete! ===")
    print(f"LoRA adapter: {output_dir / 'lora'}")
    print(f"Merged model: {output_dir / 'merged'}")
    print("\nTo use the trained model:")
    print(f"  1. Update config.json with:")
    print(f'     "speaker_lora_path": "{output_dir / "lora"}"')
    print(f"  2. Run: python server.py")



# =============================================================================
# INFERENCE HELPER
# =============================================================================

def load_trained_model(model_path: str, use_lora: bool = True):
    """
    Load the trained model for inference.
    
    Research Note: For deployment, we can either:
    1. Load LoRA adapter (smaller, requires base model)
    2. Load merged model (larger, self-contained)
    
    Args:
        model_path: Path to saved model
        use_lora: If True, load LoRA adapter; otherwise load merged model
    """
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        raise ImportError("Install unsloth: pip install unsloth")
    
    if use_lora:
        path = Path(model_path) / "lora"
    else:
        path = Path(model_path) / "merged"
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(path),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    
    FastLanguageModel.for_inference(model)
    
    return model, tokenizer


def generate_response(
    model, 
    tokenizer, 
    task: str,
    input_text: str,
    max_tokens: int = 256,
) -> str:
    """
    Generate response using trained model.
    
    Args:
        model: The fine-tuned model
        tokenizer: The tokenizer
        task: "listener" or "speaker"
        input_text: The input to process
        max_tokens: Maximum tokens to generate
    """
    if task == "listener":
        instruction = "Analyze this VTuber stream log and classify its psychological impact."
    else:
        instruction = "Generate a VTuber response with internal monologue."
    
    prompt = f"""<|im_start|>system
You are an AI assistant for a VTuber's cognitive system. Task: {task}
<|im_end|>
<|im_start|>user
{instruction}

Input:
{input_text}
<|im_end|>
<|im_start|>assistant
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        use_cache=True,
        temperature=0.7,
        top_p=0.9,
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract assistant response
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1]
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>")[0]
    
    return response.strip()


if __name__ == "__main__":
    main()
