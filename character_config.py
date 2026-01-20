"""
Character Configuration: File-based character definition for Ego-Tree.

Research Note: This module implements the "Root" configuration which represents
the IMMUTABLE core identity of the agent. Unlike the dynamic Psyche (rubber band),
the Root never changes during runtime. This separation ensures:
1. Consistent identity across sessions
2. Easy character creation/editing via YAML files
3. Clear boundary between "who I am" vs "how I'm feeling"
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any
import yaml


@dataclass
class DefenseConfig:
    """Configuration for a defense mechanism."""
    mechanism: str  # e.g., "projection", "denial"
    stress_threshold: float = 70.0
    sanity_threshold: Optional[float] = None


@dataclass
class CharacterConfig:
    """
    Complete character configuration loaded from YAML.
    
    Token Budget (~500 tokens for Root section):
    - name + race: ~10 tokens
    - lore: ~200 tokens (recommended max)
    - catchphrases: ~100 tokens (5-10 phrases)
    - speech_rules: ~100 tokens (5-10 rules)
    - personality traits: ~50 tokens
    """
    
    # === Core Identity (Static, ~500 tokens) ===
    name: str
    race: str = "Human"
    lore: str = ""  # Background story, max ~200 tokens recommended
    catchphrases: List[str] = field(default_factory=list)  # Signature phrases
    speech_rules: List[str] = field(default_factory=list)  # e.g., "Never break character"
    
    # === Personality (Big Five + Resilience) ===
    openness: float = 0.5
    conscientiousness: float = 0.5
    extraversion: float = 0.5
    agreeableness: float = 0.5
    neuroticism: float = 0.5
    resilience: float = 0.5
    
    # === Defense Mechanisms ===
    defenses: List[DefenseConfig] = field(default_factory=list)
    
    # === Response Style ===
    tone: str = "friendly"  # e.g., "sarcastic", "formal", "playful"
    forbidden_topics: List[str] = field(default_factory=list)
    preferred_emojis: List[str] = field(default_factory=list)
    
    # === Agenda (Live Context) ===
    # These are loaded at startup and can be updated at runtime via API
    initial_goal: Optional[str] = None  # What the agent is currently doing
    initial_tasks: List[str] = field(default_factory=list)  # Task queue
    long_term_aspirations: List[str] = field(default_factory=list)  # Background goals
    
    @classmethod
    def from_yaml(cls, path: str) -> "CharacterConfig":
        """
        Load character configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file
            
        Returns:
            CharacterConfig instance
        """
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        # Parse defense mechanisms
        defenses = []
        for d in data.get("defenses", []):
            if isinstance(d, dict):
                defenses.append(DefenseConfig(
                    mechanism=d.get("mechanism", "denial"),
                    stress_threshold=d.get("stress_threshold", 70.0),
                    sanity_threshold=d.get("sanity_threshold"),
                ))
            elif isinstance(d, str):
                defenses.append(DefenseConfig(mechanism=d))
        
        return cls(
            # Core Identity
            name=data.get("name", "Agent"),
            race=data.get("race", "Human"),
            lore=data.get("lore", ""),
            catchphrases=data.get("catchphrases", []),
            speech_rules=data.get("speech_rules", []),
            # Personality
            openness=data.get("openness", 0.5),
            conscientiousness=data.get("conscientiousness", 0.5),
            extraversion=data.get("extraversion", 0.5),
            agreeableness=data.get("agreeableness", 0.5),
            neuroticism=data.get("neuroticism", 0.5),
            resilience=data.get("resilience", 0.5),
            # Defenses
            defenses=defenses,
            # Response Style
            tone=data.get("tone", "friendly"),
            forbidden_topics=data.get("forbidden_topics", []),
            preferred_emojis=data.get("preferred_emojis", []),
            # Agenda (Live Context)
            initial_goal=data.get("initial_goal"),
            initial_tasks=data.get("initial_tasks", []),
            long_term_aspirations=data.get("long_term_aspirations", []),
        )
    
    def to_yaml(self, path: str) -> None:
        """Save character configuration to a YAML file."""
        data = {
            "name": self.name,
            "race": self.race,
            "lore": self.lore,
            "catchphrases": self.catchphrases,
            "speech_rules": self.speech_rules,
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism,
            "resilience": self.resilience,
            "defenses": [
                {
                    "mechanism": d.mechanism,
                    "stress_threshold": d.stress_threshold,
                    "sanity_threshold": d.sanity_threshold,
                }
                for d in self.defenses
            ],
            "tone": self.tone,
            "forbidden_topics": self.forbidden_topics,
            "preferred_emojis": self.preferred_emojis,
        }
        
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    
    def to_root_prompt(self) -> str:
        """
        Serialize core identity for LLM prompt injection.
        
        Target: ~500 tokens
        """
        sections = []
        
        # Basic identity
        sections.append(f"# Character: {self.name}")
        if self.race != "Human":
            sections.append(f"Race: {self.race}")
        
        # Lore (truncate if too long)
        if self.lore:
            lore_text = self.lore[:800]  # Roughly 200 tokens
            if len(self.lore) > 800:
                lore_text += "..."
            sections.append(f"\n## Background\n{lore_text}")
        
        # Catchphrases
        if self.catchphrases:
            sections.append("\n## Signature Phrases")
            for phrase in self.catchphrases[:10]:  # Limit to 10
                sections.append(f"- \"{phrase}\"")
        
        # Speech rules
        if self.speech_rules:
            sections.append("\n## Speech Rules")
            for rule in self.speech_rules[:10]:  # Limit to 10
                sections.append(f"- {rule}")
        
        # Tone
        sections.append(f"\n## Tone: {self.tone.title()}")
        
        return "\n".join(sections)


def load_character(name: str, characters_dir: str = "characters") -> CharacterConfig:
    """
    Load a character by name from the characters directory.
    
    Args:
        name: Character name (without extension)
        characters_dir: Directory containing character YAML files
        
    Returns:
        CharacterConfig instance
    """
    path = Path(characters_dir) / f"{name}.yaml"
    if not path.exists():
        # Try with underscores replaced by spaces
        alt_name = name.replace(" ", "_").lower()
        path = Path(characters_dir) / f"{alt_name}.yaml"
    
    if not path.exists():
        raise FileNotFoundError(f"Character config not found: {name}")
    
    return CharacterConfig.from_yaml(str(path))


def create_default_character(name: str = "Agent") -> CharacterConfig:
    """Create a default character configuration."""
    return CharacterConfig(
        name=name,
        race="Human",
        lore="A friendly AI assistant.",
        catchphrases=["Hello!", "How can I help?"],
        speech_rules=["Be helpful", "Stay in character"],
        openness=0.6,
        conscientiousness=0.5,
        extraversion=0.7,
        agreeableness=0.8,
        neuroticism=0.3,
        resilience=0.6,
        defenses=[
            DefenseConfig(mechanism="rationalization", stress_threshold=70.0),
            DefenseConfig(mechanism="denial", stress_threshold=85.0),
        ],
        tone="friendly",
    )
