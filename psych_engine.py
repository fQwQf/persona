"""
Psychological Engine: Deterministic state updates for the Rubber Band model.

Research Note: This is a CRITICAL architectural decision. LLMs are excellent
at categorical classification but notoriously unreliable at generating precise
numerical values. By having the LLM classify events (MAJOR_SETBACK, etc.) and
Python apply deterministic deltas, we get:
1. Reproducible psychological dynamics
2. Tunable parameters without retraining
3. Consistent emotional arcs across sessions

The alternative (asking LLM for "+0.12 to neuroticism") would produce:
- Inconsistent values across similar events
- Drift accumulation errors
- Untunable dynamics
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from schema import PsycheNode, BigFiveTraits, CurrentState


# =============================================================================
# IMPACT CLASSIFICATION ENUMS
# =============================================================================

class ImpactLevel(str, Enum):
    """
    Categorical impact levels for events.
    
    Research Note: These are the ONLY values the LLM can output.
    Each maps to a fixed delta, ensuring deterministic updates.
    """
    MAJOR_SETBACK = "MAJOR_SETBACK"
    MINOR_SETBACK = "MINOR_SETBACK"
    NEUTRAL = "NEUTRAL"
    MINOR_BOOST = "MINOR_BOOST"
    MAJOR_BOOST = "MAJOR_BOOST"


class Valence(str, Enum):
    """Emotional valence of an event."""
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class AffectedTrait(str, Enum):
    """Which Big Five trait is primarily affected."""
    OPENNESS = "openness"
    CONSCIENTIOUSNESS = "conscientiousness"
    EXTRAVERSION = "extraversion"
    AGREEABLENESS = "agreeableness"
    NEUROTICISM = "neuroticism"


# =============================================================================
# DETERMINISTIC DELTA MAPPINGS
# =============================================================================

# Research Note: These values are TUNABLE HYPERPARAMETERS.
# They can be adjusted based on character archetype or session needs
# WITHOUT changing any LLM prompts or retraining.

STRESS_DELTAS: Dict[ImpactLevel, float] = {
    ImpactLevel.MAJOR_SETBACK: 20.0,   # Significant stress increase
    ImpactLevel.MINOR_SETBACK: 8.0,    # Moderate stress increase
    ImpactLevel.NEUTRAL: 0.0,          # No change
    ImpactLevel.MINOR_BOOST: -5.0,     # Slight stress relief
    ImpactLevel.MAJOR_BOOST: -12.0,    # Significant stress relief
}

TRAIT_DELTAS: Dict[ImpactLevel, float] = {
    ImpactLevel.MAJOR_SETBACK: 0.15,   # Large trait perturbation
    ImpactLevel.MINOR_SETBACK: 0.08,   # Moderate perturbation
    ImpactLevel.NEUTRAL: 0.0,          # No change
    ImpactLevel.MINOR_BOOST: 0.05,     # Small positive shift
    ImpactLevel.MAJOR_BOOST: 0.10,     # Larger positive shift
}

SANITY_DELTAS: Dict[ImpactLevel, float] = {
    ImpactLevel.MAJOR_SETBACK: -8.0,   # Significant sanity hit
    ImpactLevel.MINOR_SETBACK: -3.0,   # Minor sanity hit
    ImpactLevel.NEUTRAL: 0.0,          # No change
    ImpactLevel.MINOR_BOOST: 2.0,      # Slight sanity recovery
    ImpactLevel.MAJOR_BOOST: 5.0,      # Good sanity recovery
}

# Decay factor for snap-back: current = current * DECAY + base * (1 - DECAY)
SNAP_BACK_DECAY = 0.9


# =============================================================================
# EVENT CLASSIFICATION RESULT
# =============================================================================

@dataclass
class EventClassification:
    """
    Parsed result of LLM event classification.
    
    Research Note: This is the interface between LLM output and Python logic.
    The LLM produces JSON with these fields; we parse and validate here.
    """
    impact_level: ImpactLevel
    valence: Valence
    primary_trait_affected: AffectedTrait
    triggers_defense: bool = False
    
    @classmethod
    def from_dict(cls, data: dict) -> "EventClassification":
        """Parse from LLM JSON output."""
        return cls(
            impact_level=ImpactLevel(data.get("impact_level", "NEUTRAL")),
            valence=Valence(data.get("valence", "NEUTRAL")),
            primary_trait_affected=AffectedTrait(
                data.get("primary_trait_affected", "neuroticism")
            ),
            triggers_defense=data.get("triggers_defense", False),
        )
    
    @classmethod
    def neutral(cls) -> "EventClassification":
        """Create a neutral classification (fallback)."""
        return cls(
            impact_level=ImpactLevel.NEUTRAL,
            valence=Valence.NEUTRAL,
            primary_trait_affected=AffectedTrait.NEUROTICISM,
            triggers_defense=False,
        )


# =============================================================================
# PSYCH ENGINE
# =============================================================================

class PsychEngine:
    """
    Deterministic psychological state engine.
    
    Research Note: This engine implements the "Rubber Band" dynamics:
    1. Events stretch the CurrentState away from BasePersonality
    2. Over time, the state snaps back toward base
    
    The key insight is that CLASSIFICATION is LLM's job, but CALCULATION
    is Python's job. This separation ensures reproducibility and tunability.
    """
    
    def __init__(
        self,
        stress_deltas: Optional[Dict[ImpactLevel, float]] = None,
        trait_deltas: Optional[Dict[ImpactLevel, float]] = None,
        sanity_deltas: Optional[Dict[ImpactLevel, float]] = None,
        decay_factor: float = SNAP_BACK_DECAY,
    ):
        """
        Initialize the engine with optional custom deltas.
        
        Args:
            stress_deltas: Custom stress impact mapping
            trait_deltas: Custom trait perturbation mapping
            sanity_deltas: Custom sanity impact mapping
            decay_factor: Snap-back decay (0.0 = instant, 1.0 = no decay)
        """
        self.stress_deltas = stress_deltas or STRESS_DELTAS
        self.trait_deltas = trait_deltas or TRAIT_DELTAS
        self.sanity_deltas = sanity_deltas or SANITY_DELTAS
        self.decay_factor = decay_factor
    
    def compute_deltas(
        self, classification: EventClassification
    ) -> Dict[str, float]:
        """
        Compute deterministic deltas from an event classification.
        
        Research Note: This is pure computation - no LLM involved.
        Given a classification, the deltas are ALWAYS the same.
        
        Returns:
            Dict with keys: stress_delta, sanity_delta, trait_name, trait_delta
        """
        impact = classification.impact_level
        
        # Base deltas from impact level
        stress_delta = self.stress_deltas[impact]
        sanity_delta = self.sanity_deltas[impact]
        trait_delta = self.trait_deltas[impact]
        
        # Adjust trait delta direction based on valence and trait
        # Negative events increase neuroticism, decrease others
        # Positive events do the opposite
        trait_name = classification.primary_trait_affected.value
        
        if classification.valence == Valence.NEGATIVE:
            if trait_name == "neuroticism":
                trait_delta = abs(trait_delta)  # Increases neuroticism
            else:
                trait_delta = -abs(trait_delta)  # Decreases other traits
        elif classification.valence == Valence.POSITIVE:
            if trait_name == "neuroticism":
                trait_delta = -abs(trait_delta)  # Decreases neuroticism
            else:
                trait_delta = abs(trait_delta)  # Increases other traits
        else:
            trait_delta = 0.0  # Neutral = no trait change
        
        return {
            "stress_delta": stress_delta,
            "sanity_delta": sanity_delta,
            "trait_name": trait_name,
            "trait_delta": trait_delta,
        }
    
    def apply_event(
        self, 
        psyche: PsycheNode, 
        classification: EventClassification
    ) -> CurrentState:
        """
        Apply an event's psychological impact to the current state.
        
        Research Note: This mutates ONLY the CurrentState (elastic),
        never the BasePersonality (anchor). The rubber band stretches
        but the anchor stays fixed.
        
        Args:
            psyche: The agent's PsycheNode
            classification: Parsed event classification
            
        Returns:
            New CurrentState with applied impacts
        """
        deltas = self.compute_deltas(classification)
        current = psyche.current
        
        # Apply stress delta (clamped to 0-100)
        new_stress = max(0.0, min(100.0, 
            current.stress_meter + deltas["stress_delta"]
        ))
        
        # Apply sanity delta (clamped to 0-100)
        new_sanity = max(0.0, min(100.0,
            current.sanity + deltas["sanity_delta"]
        ))
        
        # Apply trait perturbation
        new_traits_dict = {}
        for trait in ["openness", "conscientiousness", "extraversion", 
                      "agreeableness", "neuroticism"]:
            old_val = getattr(current.current_big_five, trait)
            if trait == deltas["trait_name"]:
                new_val = max(0.0, min(1.0, old_val + deltas["trait_delta"]))
            else:
                new_val = old_val
            new_traits_dict[trait] = new_val
        
        new_big_five = BigFiveTraits(**new_traits_dict)
        
        return CurrentState(
            current_big_five=new_big_five,
            stress_meter=new_stress,
            sanity=new_sanity,
        )
    
    def apply_snap_back(
        self, 
        psyche: PsycheNode,
        time_units: float = 1.0,
    ) -> CurrentState:
        """
        Apply the snap-back decay toward base personality.
        
        Research Note: This is the "rubber band returning to rest" motion.
        Each tick, the current state moves toward the base by a factor
        determined by (1 - decay_factor) * resilience.
        
        Formula: current = current * decay + base * (1 - decay)
        Modified by resilience: higher resilience = faster return
        
        Args:
            psyche: The agent's PsycheNode
            time_units: How much "time" has passed (multiplier)
            
        Returns:
            New CurrentState moved toward base
        """
        base = psyche.base
        current = psyche.current
        
        # Effective decay factor (resilience speeds up recovery)
        effective_decay = self.decay_factor ** (time_units * (1 + base.resilience))
        recovery_factor = 1 - effective_decay
        
        # Snap back stress toward 0
        new_stress = current.stress_meter * effective_decay
        
        # Snap back sanity toward 100
        new_sanity = current.sanity + (100.0 - current.sanity) * recovery_factor
        
        # Snap back each trait toward base
        new_traits_dict = {}
        for trait in ["openness", "conscientiousness", "extraversion",
                      "agreeableness", "neuroticism"]:
            current_val = getattr(current.current_big_five, trait)
            base_val = getattr(base.base_big_five, trait)
            
            # Move toward base
            new_val = current_val * effective_decay + base_val * recovery_factor
            new_traits_dict[trait] = new_val
        
        new_big_five = BigFiveTraits(**new_traits_dict)
        
        return CurrentState(
            current_big_five=new_big_five,
            stress_meter=new_stress,
            sanity=new_sanity,
        )
    
    def get_state_summary(self, psyche: PsycheNode) -> Dict[str, any]:
        """
        Get a summary of current psychological state.
        
        Useful for logging and debugging.
        """
        current = psyche.current
        base = psyche.base
        
        return {
            "stress": current.stress_meter,
            "sanity": current.sanity,
            "drift": psyche.get_personality_drift(),
            "current_big_five": current.current_big_five.to_dict(),
            "base_big_five": base.base_big_five.to_dict(),
            "active_defenses": [d.value for d in psyche.get_active_defenses()],
        }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def parse_llm_classification(llm_output: str) -> EventClassification:
    """
    Parse LLM JSON output into EventClassification.
    
    Research Note: Robust parsing with fallback to neutral.
    LLM outputs can be messy; we handle gracefully.
    """
    import json
    import re
    
    # Try to extract JSON from the output
    json_match = re.search(r'\{[^}]+\}', llm_output, re.DOTALL)
    
    if json_match:
        try:
            data = json.loads(json_match.group())
            return EventClassification.from_dict(data)
        except (json.JSONDecodeError, ValueError, KeyError):
            pass
    
    # Fallback to neutral classification
    return EventClassification.neutral()
