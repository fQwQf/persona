"""
Model Configuration: Centralized configuration for Retriever and Speaker models.

Research Note: This module enables clean separation between:
1. RETRIEVER: Handles HyDE query generation and defense mechanism judgment
   - Optimized for structured output (JSON) and intent extraction
   - Typically smaller model (7B) is sufficient
   
2. SPEAKER: Handles response synthesis with character voice
   - Optimized for language style and personality consistency
   - Can be upgraded to larger models (14B, 72B) for better quality

This separation allows independent scaling and fine-tuning of each component.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class ModelEndpoint:
    """
    Configuration for a single model endpoint.
    
    Args:
        model_name: HuggingFace model ID (e.g., 'unsloth/Qwen3-8B-Instruct-bnb-4bit')
                    or local path to model directory
        max_tokens: Maximum tokens to generate
        lora_path: Optional path to LoRA adapter directory
    """
    model_name: str
    max_tokens: int = 100
    lora_path: Optional[str] = None



@dataclass
class DualModelConfig:
    """
    Configuration for the dual-model architecture.
    
    Research Note: This configuration enables:
    1. Independent model selection for Retriever vs Speaker
    2. Different endpoints (local Ollama vs remote API)
    3. Easy upgrades without code changes
    
    Usage:
        config = DualModelConfig.default()
        config = DualModelConfig.with_large_speaker()
        config = DualModelConfig.from_env()
    """
    
    # System 1: Fast reflex (shared, always small)
    reflex_model: ModelEndpoint = field(
        default_factory=lambda: ModelEndpoint(
            model_name="Qwen/Qwen3-0.6B",
            max_tokens=100,
        )
    )
    
    # Retriever: HyDE query generation and defense checks
    retriever_model: ModelEndpoint = field(
        default_factory=lambda: ModelEndpoint(
            model_name="Qwen/Qwen3-8B",
            max_tokens=500,
        )
    )
    
    # Speaker: Response synthesis with character voice
    speaker_model: ModelEndpoint = field(
        default_factory=lambda: ModelEndpoint(
            model_name="Qwen/Qwen3-8B",
            max_tokens=1000,
        )
    )
    
    # Fine-tuned model paths (optional, for trained adapters)
    retriever_lora_path: Optional[str] = None
    speaker_lora_path: Optional[str] = None
    
    @classmethod
    def default(cls) -> "DualModelConfig":
        """Default configuration with same model for retriever and speaker."""
        return cls()
    
    @classmethod
    def with_large_speaker(cls, speaker_model: str = "qwen3:14b") -> "DualModelConfig":
        """Configuration with a larger speaker model for better response quality."""
        return cls(
            speaker_model=ModelEndpoint(
                model_name=speaker_model,
                max_tokens=300,
            )
        )
    
    @classmethod
    def with_trained_models(
        cls,
        retriever_path: str = "models/ego-tree-retriever-7b",
        speaker_path: str = "models/ego-tree-speaker-14b",
    ) -> "DualModelConfig":
        """Configuration using fine-tuned models."""
        return cls(
            retriever_lora_path=retriever_path,
            speaker_lora_path=speaker_path,
        )
    
    @classmethod
    def from_env(cls) -> "DualModelConfig":
        """Load configuration from environment variables."""
        return cls(
            reflex_model=ModelEndpoint(
                model_name=os.getenv("EGO_REFLEX_MODEL", "Qwen/Qwen3-0.6B"),
                lora_path=os.getenv("EGO_REFLEX_LORA"),
            ),
            retriever_model=ModelEndpoint(
                model_name=os.getenv("EGO_RETRIEVER_MODEL", "Qwen/Qwen3-8B"),
                lora_path=os.getenv("EGO_RETRIEVER_LORA"),
            ),
            speaker_model=ModelEndpoint(
                model_name=os.getenv("EGO_SPEAKER_MODEL", "Qwen/Qwen3-8B"),
                lora_path=os.getenv("EGO_SPEAKER_LORA"),
            ),
            retriever_lora_path=os.getenv("EGO_RETRIEVER_LORA"),
            speaker_lora_path=os.getenv("EGO_SPEAKER_LORA"),
        )
    
    @classmethod
    def from_json(cls, path: str = "config.json") -> "DualModelConfig":
        """
        Load configuration from a JSON file.
        
        Args:
            path: Path to JSON config file
            
        Returns:
            DualModelConfig instance
            
        Example config.json:
            {
              "reflex": {"model_name": "Qwen/Qwen3-0.6B"},
              "retriever": {"model_name": "Qwen/Qwen3-8B", "lora_path": "models/ego-retriever-v1/lora"},
              "speaker": {"model_name": "Qwen/Qwen3-8B", "lora_path": "models/ego-speaker-v1/lora"},
              "retriever_lora_path": "models/ego-retriever-v1/lora",
              "speaker_lora_path": "models/ego-speaker-v1/lora"
            }
        """
        import json
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        def parse_endpoint(key: str, default_model: str) -> ModelEndpoint:
            endpoint_data = data.get(key, {})
            return ModelEndpoint(
                model_name=endpoint_data.get("model_name", default_model),
                max_tokens=endpoint_data.get("max_tokens", 100),
                lora_path=endpoint_data.get("lora_path"),
            )
        
        return cls(
            reflex_model=parse_endpoint("reflex", "Qwen/Qwen3-0.6B"),
            retriever_model=parse_endpoint("retriever", "Qwen/Qwen3-8B"),
            speaker_model=parse_endpoint("speaker", "Qwen/Qwen3-8B"),
            retriever_lora_path=data.get("retriever_lora_path"),
            speaker_lora_path=data.get("speaker_lora_path"),
        )
    
    def to_json(self, path: str = "config.json") -> None:
        """
        Save configuration to a JSON file.
        
        Args:
            path: Path to save JSON config
        """
        import json
        
        data = {
            "reflex": {
                "model_name": self.reflex_model.model_name,
                "max_tokens": self.reflex_model.max_tokens,
            },
            "retriever": {
                "model_name": self.retriever_model.model_name,
                "max_tokens": self.retriever_model.max_tokens,
                "lora_path": self.retriever_model.lora_path,
            },
            "speaker": {
                "model_name": self.speaker_model.model_name,
                "max_tokens": self.speaker_model.max_tokens,
                "lora_path": self.speaker_model.lora_path,
            },
            "retriever_lora_path": self.retriever_lora_path,
            "speaker_lora_path": self.speaker_lora_path,
        }
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def summary(self) -> str:
        """Get a human-readable summary of the configuration."""
        lines = [
            "=== Dual Model Configuration ===",
            f"Reflex:    {self.reflex_model.model_name} @ {self.reflex_model.base_url}",
            f"Retriever: {self.retriever_model.model_name} @ {self.retriever_model.base_url}",
            f"Speaker:   {self.speaker_model.model_name} @ {self.speaker_model.base_url}",
        ]
        if self.retriever_lora_path:
            lines.append(f"Retriever LoRA: {self.retriever_lora_path}")
        if self.speaker_lora_path:
            lines.append(f"Speaker LoRA:   {self.speaker_lora_path}")
        return "\n".join(lines)


# =============================================================================
# CONVENIENCE PRESETS
# =============================================================================

# Default: Same 7B model for everything
DEFAULT_CONFIG = DualModelConfig.default()

# Upgraded: 7B retriever + 14B speaker
UPGRADED_CONFIG = DualModelConfig.with_large_speaker()

# Production: Fine-tuned models
PRODUCTION_CONFIG = DualModelConfig.with_trained_models()

# Default config file path
DEFAULT_CONFIG_PATH = "config.json"


def load_config(path: Optional[str] = None) -> DualModelConfig:
    """
    Load configuration with fallback chain:
    1. If path provided, load from JSON file
    2. If config.json exists, load from it
    3. Fall back to environment variables
    4. Fall back to defaults
    
    Args:
        path: Optional explicit path to config file
        
    Returns:
        DualModelConfig instance
    """
    import os.path
    
    # Explicit path provided
    if path and os.path.exists(path):
        print(f"Loading config from: {path}")
        return DualModelConfig.from_json(path)
    
    # Default config.json exists
    if os.path.exists(DEFAULT_CONFIG_PATH):
        print(f"Loading config from: {DEFAULT_CONFIG_PATH}")
        return DualModelConfig.from_json(DEFAULT_CONFIG_PATH)
    
    # Check for environment variables
    if any(os.getenv(key) for key in ["EGO_SPEAKER_MODEL", "EGO_RETRIEVER_MODEL"]):
        print("Loading config from environment variables")
        return DualModelConfig.from_env()
    
    # Default
    print("Using default configuration")
    return DualModelConfig.default()
