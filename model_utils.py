"""
Model Utility for Ego-Tree.

Handles model downloading and path resolution, supporting both HuggingFace
and ModelScope (Aliyun).
"""

import os
from pathlib import Path
from typing import Optional

def get_model_path(model_name: str, use_modelscope: bool = False, cache_dir: str = "./models/cache") -> str:
    """
    Get the local path for a model, downloading it if necessary.
    
    Args:
        model_name: Name of the model (e.g., "Qwen/Qwen3-0.6B")
        use_modelscope: Whether to use ModelScope instead of HuggingFace
        cache_dir: Directory to cache downloaded models
        
    Returns:
        str: Absolute path to the model or the model name if not using specific download logic
    """
    if not use_modelscope:
        # Default behavior: Let Unsloth/Transformers handle it via HuggingFace
        # unless it's already a local path
        return model_name

    # If it's a local path, just return it
    if os.path.exists(model_name):
        return model_name

    try:
        from modelscope import snapshot_download
    except ImportError:
        raise ImportError("Please install modelscope: pip install modelscope")

    print(f"⬇️ Downloading {model_name} from ModelScope...")
    
    # Map common HuggingFace IDs to ModelScope IDs if needed
    # For now, we assume the user provides a valid ModelScope ID or we try the same name
    # Many models on ModelScope mirror the format, e.g. "Qwen/Qwen2.5-7B-Instruct"
    
    try:
        model_dir = snapshot_download(model_name, cache_dir=cache_dir)
        print(f"✅ Model downloaded to: {model_dir}")
        return model_dir
    except Exception as e:
        print(f"❌ Failed to download from ModelScope: {e}")
        print("Trying fallback mappings...")
        
        # Simple fallback mapping for Qwen models if the direct name fails
        # This is a heuristic; user might need to specify exact ModelScope ID in config
        if "Qwen/Qwen3" in model_name:
             # Hypothetical mapping, as Qwen3 might not be on ModelScope yet under the exact same ID
             # or might require a different namespace. 
             # For this implementation, we will trust the user provided name first.
             pass
             
        raise e
