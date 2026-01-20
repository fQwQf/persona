"""
Ego-Tree Schema: Core Data Structures for Cognitive-Mnemonic Architecture

Research Note: This module implements a strict separation between "Stable Traits" 
(Anchors) and "Fluctuating States" (Elastic). This "Rubber Band" topology ensures 
that temporary emotional perturbations naturally decay back to baseline personality,
solving the "Static Persona" problem where agents either never change or drift 
irreversibly from their character.

Research Note: The Accordion Memory structure (saga) maintains narrative continuity
by keeping recent events in full fidelity (RawEventNode) while compressing older 
events into summaries (SummaryNode). This outperforms blind RAG by preserving the
active narrative arc within the context window, avoiding costly retrieval latency
for information that should be immediately accessible.
"""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator, ConfigDict


# =============================================================================
# PSYCHOLOGY LAYER: The "Rubber Band" Topology
# =============================================================================

class BigFiveTraits(BaseModel):
    """
    Big Five personality dimensions (OCEAN model).
    All values normalized to 0.0-1.0 range.
    
    Research Note: Using continuous floats rather than discrete levels allows
    for subtle personality shifts that feel more natural. The elastic current
    state can drift within bounds while the anchor remains fixed.
    """
    openness: float = Field(default=0.5, ge=0.0, le=1.0)
    conscientiousness: float = Field(default=0.5, ge=0.0, le=1.0)
    extraversion: float = Field(default=0.5, ge=0.0, le=1.0)
    agreeableness: float = Field(default=0.5, ge=0.0, le=1.0)
    neuroticism: float = Field(default=0.5, ge=0.0, le=1.0)

    def to_dict(self) -> Dict[str, float]:
        return {
            "O": self.openness,
            "C": self.conscientiousness,
            "E": self.extraversion,
            "A": self.agreeableness,
            "N": self.neuroticism,
        }
    
    def distance_from(self, other: BigFiveTraits) -> float:
        """Calculate Euclidean distance between two personality states."""
        return sum(
            (getattr(self, trait) - getattr(other, trait)) ** 2
            for trait in ["openness", "conscientiousness", "extraversion", 
                          "agreeableness", "neuroticism"]
        ) ** 0.5


class BasePersonality(BaseModel):
    """
    The Anchor: Immutable personality foundation during a streaming session.
    
    Research Note: This is the "home position" of the rubber band. No matter
    how far the CurrentState stretches, it will always trend back here.
    The resilience parameter controls snap-back speed, modeling individual
    differences in emotional regulation capacity.
    """
    base_big_five: BigFiveTraits = Field(default_factory=BigFiveTraits)
    resilience: float = Field(
        default=0.5, 
        ge=0.0, 
        le=1.0,
        description="Recovery rate: 0.0=slow recovery, 1.0=instant snap-back"
    )
    
    model_config = ConfigDict(frozen=True)  # Enforce immutability


class CurrentState(BaseModel):
    """
    The Elastic: Fluctuating psychological state that responds to events.
    
    Research Note: This layer captures moment-to-moment emotional shifts.
    Unlike static persona approaches, this allows the agent to feel "alive"
    by showing appropriate emotional responses while maintaining long-term
    character consistency through the rubber-band mechanism.
    """
    current_big_five: BigFiveTraits = Field(default_factory=BigFiveTraits)
    stress_meter: float = Field(
        default=0.0, 
        ge=0.0, 
        le=100.0,
        description="Current stress level (0-100)"
    )
    sanity: float = Field(
        default=100.0, 
        ge=0.0, 
        le=100.0,
        description="Mental stability (0-100, lower = more erratic)"
    )
    
    def is_stressed(self, threshold: float = 50.0) -> bool:
        return self.stress_meter >= threshold
    
    def is_unstable(self, threshold: float = 30.0) -> bool:
        return self.sanity <= threshold


class DefenseMechanism(str, Enum):
    """
    Freudian defense mechanisms available to the agent.
    
    Research Note: These drive Intent-Driven Retrieval. When a mechanism
    activates, it biases WHAT memories the agent searches for and HOW
    it interprets them. This is fundamentally different from RAG where
    retrieval is psychologically neutral.
    """
    DENIAL = "denial"
    PROJECTION = "projection"
    RATIONALIZATION = "rationalization"
    DISPLACEMENT = "displacement"
    SUBLIMATION = "sublimation"
    REPRESSION = "repression"
    REGRESSION = "regression"
    REACTION_FORMATION = "reaction_formation"


class DefenseThreshold(BaseModel):
    """Activation condition for a defense mechanism."""
    mechanism: DefenseMechanism
    stress_threshold: float = Field(
        default=70.0, 
        ge=0.0, 
        le=100.0,
        description="Stress level required to trigger this mechanism"
    )
    sanity_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Sanity level below which this triggers (optional)"
    )
    
    def is_triggered(self, stress: float, sanity: float) -> bool:
        stress_triggered = stress >= self.stress_threshold
        sanity_triggered = (
            self.sanity_threshold is not None and sanity <= self.sanity_threshold
        )
        return stress_triggered or sanity_triggered


class DefenseRegistry(BaseModel):
    """
    Registry of available defense mechanisms and their activation thresholds.
    
    Research Note: This enables "psychological realism" - the agent doesn't
    just respond to stress, it responds in character-appropriate ways.
    A high-neuroticism character might default to Projection, while a
    high-conscientiousness character might use Rationalization.
    """
    mechanisms: List[DefenseThreshold] = Field(default_factory=list)
    
    def get_active_mechanisms(
        self, stress: float, sanity: float
    ) -> List[DefenseMechanism]:
        """Return all mechanisms currently triggered by the psychological state."""
        return [
            threshold.mechanism
            for threshold in self.mechanisms
            if threshold.is_triggered(stress, sanity)
        ]
    
    def add_mechanism(
        self, 
        mechanism: DefenseMechanism, 
        stress_threshold: float = 70.0,
        sanity_threshold: Optional[float] = None
    ) -> None:
        self.mechanisms.append(
            DefenseThreshold(
                mechanism=mechanism,
                stress_threshold=stress_threshold,
                sanity_threshold=sanity_threshold
            )
        )


class PsycheNode(BaseModel):
    """
    Complete psychological profile combining Anchor + Elastic + Defenses.
    
    Research Note: This unified node is the agent's "soul" - it knows both
    WHO it fundamentally is (BasePersonality) and HOW it currently feels
    (CurrentState), plus WHAT coping mechanisms it has available.
    """
    base: BasePersonality = Field(default_factory=BasePersonality)
    current: CurrentState = Field(default_factory=CurrentState)
    defenses: DefenseRegistry = Field(default_factory=DefenseRegistry)
    
    def model_post_init(self, __context) -> None:
        """Initialize current state to match base personality."""
        if self.current.current_big_five == BigFiveTraits():
            # Copy base traits to current if current is at defaults
            self.current.current_big_five = self.base.base_big_five.model_copy()
    
    def get_personality_drift(self) -> float:
        """
        Calculate how far current state has drifted from base personality.
        
        Research Note: This metric can trigger "identity crisis" events
        if the agent drifts too far, or "stability bonus" if it stays centered.
        """
        return self.current.current_big_five.distance_from(self.base.base_big_five)
    
    def get_active_defenses(self) -> List[DefenseMechanism]:
        """Return currently triggered defense mechanisms."""
        return self.defenses.get_active_mechanisms(
            self.current.stress_meter,
            self.current.sanity
        )


# =============================================================================
# MEMORY LAYER: The "Accordion" Structure
# =============================================================================

class EmotionalValence(str, Enum):
    """Emotional coloring of a memory."""
    VERY_NEGATIVE = "very_negative"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    VERY_POSITIVE = "very_positive"


class RawEventNode(BaseModel):
    """
    Full-fidelity memory of a recent event.
    
    Research Note: These are kept in the context window for immediate access.
    Unlike RAG where recent events might be equally buried as old ones,
    the Accordion structure guarantees recent events are always accessible
    without retrieval latency.
    """
    id: str = Field(description="Unique identifier for this event")
    timestamp: datetime = Field(default_factory=datetime.now)
    content: str = Field(description="Full text of the event/interaction")
    emotional_valence: EmotionalValence = Field(default=EmotionalValence.NEUTRAL)
    importance_score: float = Field(
        default=0.5, 
        ge=0.0, 
        le=1.0,
        description="How significant this event is (affects compression priority)"
    )
    tags: List[str] = Field(default_factory=list)
    
    def to_prompt_line(self) -> str:
        """Serialize for LLM context."""
        valence_marker = {
            EmotionalValence.VERY_NEGATIVE: "😰",
            EmotionalValence.NEGATIVE: "😕",
            EmotionalValence.NEUTRAL: "😐",
            EmotionalValence.POSITIVE: "🙂",
            EmotionalValence.VERY_POSITIVE: "😄",
        }.get(self.emotional_valence, "")
        
        time_str = self.timestamp.strftime("%H:%M")
        return f"[{time_str}]{valence_marker} {self.content}"


class SummaryNode(BaseModel):
    """
    Compressed memory of multiple folded events.
    
    Research Note: This is the "contraction" phase of the Accordion.
    Old RawEventNodes are folded into summaries to prevent context explosion.
    The vector_id allows deep retrieval if the agent needs to "remember"
    specific details, but the summary itself provides narrative continuity.
    """
    id: str = Field(description="Unique identifier for this summary")
    time_range_start: datetime
    time_range_end: datetime
    summary_text: str = Field(description="Condensed narrative of the period")
    event_count: int = Field(description="Number of events folded into this summary")
    vector_id: Optional[str] = Field(
        default=None,
        description="Pointer to Cold Storage (ChromaDB) for deep retrieval"
    )
    key_emotions: List[EmotionalValence] = Field(default_factory=list)
    importance_score: float = Field(
        default=0.5, 
        ge=0.0, 
        le=1.0,
        description="Aggregated importance of folded events"
    )
    
    def to_prompt_line(self) -> str:
        """Serialize for LLM context (compressed format)."""
        start_str = self.time_range_start.strftime("%H:%M")
        end_str = self.time_range_end.strftime("%H:%M")
        return f"[{start_str}-{end_str}|{self.event_count} events] {self.summary_text}"


# Type alias for saga nodes
SagaNode = Union[RawEventNode, SummaryNode, "IndexNode"]


class IndexNode(BaseModel):
    """
    Lightweight pointer to archived content in cold storage.
    
    Research Note: When SummaryNodes are archived to ChromaDB, they're
    replaced with IndexNodes to maintain narrative continuity without
    token cost. The chapter_title provides at-a-glance context, while
    vector_id enables deep retrieval if the agent needs to "remember"
    specific details from that period.
    
    This is the deepest "contraction" of the Accordion - just a title
    and a pointer, consuming minimal context window space.
    """
    id: str = Field(description="Unique identifier for this index")
    chapter_title: str = Field(
        description="Human-readable chapter title, e.g., 'Chapter 1: The Failed Boss Fight'"
    )
    vector_id: str = Field(description="ChromaDB reference for deep retrieval")
    time_range_start: datetime
    time_range_end: datetime
    event_count: int = Field(
        default=0,
        description="Total events represented by this chapter"
    )
    
    def to_prompt_line(self) -> str:
        """Serialize for LLM context (minimal footprint)."""
        return f"📖 {self.chapter_title}"


class RootNode(BaseModel):
    """
    Static core identity of the agent (~500 tokens).
    
    Research Note: This is the IMMUTABLE foundation that never changes during
    a session. Unlike Psyche (which fluctuates) and Saga (which grows/compresses),
    the Root is fixed. This separation ensures:
    1. Consistent identity across sessions
    2. Easy character editing via external config files
    3. Clear budget allocation for the context window
    
    Token Budget Target: ~500 tokens
    - name + race: ~10 tokens
    - lore: ~200 tokens (max)
    - catchphrases: ~100 tokens
    - speech_rules: ~100 tokens
    """
    name: str = Field(default="Agent", description="Character name")
    race: str = Field(default="Human", description="Character race/species")
    lore: str = Field(default="", description="Background story (max ~200 tokens)")
    catchphrases: List[str] = Field(
        default_factory=list, 
        description="Signature phrases the character uses"
    )
    speech_rules: List[str] = Field(
        default_factory=list, 
        description="Rules for how the character speaks"
    )
    tone: str = Field(default="friendly", description="Overall communication style")
    
    model_config = ConfigDict(frozen=True)  # Enforce immutability
    
    def to_prompt_section(self) -> str:
        """
        Serialize for LLM prompt injection.
        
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
        
        # Catchphrases (limit to 5 for token budget)
        if self.catchphrases:
            sections.append("\n## Signature Phrases")
            for phrase in self.catchphrases[:5]:
                sections.append(f'- "{phrase}"')
        
        # Speech rules (limit to 5)
        if self.speech_rules:
            sections.append("\n## Speech Rules")
            for rule in self.speech_rules[:5]:
                sections.append(f"- {rule}")
        
        # Tone
        sections.append(f"\n## Tone: {self.tone.title()}")
        
        return "\n".join(sections)


class TaskItem(BaseModel):
    """
    A task with completion status.
    
    Research Note: Having explicit completion status allows the agent to know
    what has been accomplished vs what is still pending, providing better
    context for decision-making.
    """
    task: str = Field(description="The task description")
    completed: bool = Field(default=False, description="Whether the task is completed")


class Agenda(BaseModel):
    """
    Agent's current goals and task queue.
    
    Research Note: Separating agenda from memory allows for goal-directed
    behavior that persists across context windows. The task queue enables
    multi-step planning that unfolds over time.
    """
    current_goal: Optional[str] = Field(
        default=None,
        description="The agent's current primary objective"
    )
    task_queue: List[TaskItem] = Field(
        default_factory=list,
        description="Ordered list of tasks with completion status"
    )
    long_term_aspirations: List[str] = Field(
        default_factory=list,
        description="Background goals that inform behavior"
    )
    
    def push_task(self, task: str) -> None:
        """Add a new task to the queue."""
        self.task_queue.append(TaskItem(task=task, completed=False))
    
    def pop_task(self) -> Optional[str]:
        """Remove and return the first incomplete task."""
        for i, item in enumerate(self.task_queue):
            if not item.completed:
                return self.task_queue.pop(i).task
        return None
    
    def toggle_task(self, index: int) -> bool:
        """Toggle completion status of a task. Returns new status."""
        if 0 <= index < len(self.task_queue):
            self.task_queue[index].completed = not self.task_queue[index].completed
            return self.task_queue[index].completed
        return False
    
    def to_prompt_section(self) -> str:
        lines = []
        if self.current_goal:
            lines.append(f"🎯 Current Goal: {self.current_goal}")
        if self.task_queue:
            lines.append("📋 Task Queue:")
            for i, item in enumerate(self.task_queue[:5], 1):  # Limit to 5
                status = "[x]" if item.completed else "[ ]"
                lines.append(f"  {i}. {status} {item.task}")
        return "\n".join(lines)


class MemoryTree(BaseModel):
    """
    The complete Ego-Tree: Root + Psychology + Memory + Agenda.
    
    Research Note: This is the context-resident representation of the agent's
    entire cognitive state. Token budget allocation (target: 2k-3k tokens):
    
    - Root (~500 tokens): Static identity
    - Psyche (~300 tokens): Dynamic psychological state
    - Saga (~1500 tokens): Episodic memory (elastic via Accordion)
    - Agenda (~500 tokens): Current goals and tasks
    
    The to_prompt_context() method serializes this into an LLM-optimized format.
    """
    root: RootNode = Field(default_factory=RootNode)
    psyche: PsycheNode = Field(default_factory=PsycheNode)
    saga: List[SagaNode] = Field(
        default_factory=list,
        description="The Accordion branch: mixed Raw and Summary nodes"
    )
    agenda: Agenda = Field(default_factory=Agenda)
    
    # Metadata (legacy compatibility)
    agent_name: str = Field(default="Agent")
    session_start: datetime = Field(default_factory=datetime.now)
    
    def get_recent_events(self, count: int = 10) -> List[RawEventNode]:
        """Get the N most recent raw events."""
        raw_events = [node for node in self.saga if isinstance(node, RawEventNode)]
        return raw_events[-count:]
    
    def get_summaries(self) -> List[SummaryNode]:
        """Get all summary nodes."""
        return [node for node in self.saga if isinstance(node, SummaryNode)]
    
    def to_prompt_context(self, max_tokens: int = 3000) -> str:
        """
        Serialize the tree for LLM prompt injection.
        
        Token Budget (target: 2k-3k tokens):
        1. Root (~500 tokens): Static identity
        2. Psyche (~300 tokens): Current psychological state
        3. Saga (~1500 tokens): Recent events + summaries
        4. Agenda (~500 tokens): Goals and tasks
        
        This ordering ensures the LLM knows WHO it is before HOW it feels.
        """
        sections = []
        
        # === Section 1: Core Identity (Root, ~500 tokens) ===
        root_section = self.root.to_prompt_section()
        sections.append(root_section)
        
        # === Section 2: Current Psychological State (~300 tokens) ===
        current = self.psyche.current
        big_five = current.current_big_five.to_dict()
        
        sections.append("\n## Current Mental State")
        sections.append(f"Stress: {current.stress_meter:.0f}/100 | Sanity: {current.sanity:.0f}/100")
        sections.append(
            f"Personality Now: O={big_five['O']:.2f} C={big_five['C']:.2f} "
            f"E={big_five['E']:.2f} A={big_five['A']:.2f} N={big_five['N']:.2f}"
        )
        
        # Active Defense Mechanisms
        active_defenses = self.psyche.get_active_defenses()
        if active_defenses:
            sections.append("\n## Active Coping Mechanisms")
            sections.append(", ".join(d.value.replace("_", " ").title() for d in active_defenses))
        
        # Personality drift
        base_big_five = self.psyche.base.base_big_five.to_dict()
        drift = self.psyche.get_personality_drift()
        sections.append(f"\nPersonality Drift: {drift:.3f} | Resilience: {self.psyche.base.resilience:.2f}")
        
        # === Section 3: Agenda (~500 tokens) ===
        agenda_section = self.agenda.to_prompt_section()
        if agenda_section:
            sections.append(f"\n{agenda_section}")
        
        # === Section 4: Recent Events (Fresh stage, ~800 tokens) ===
        recent_events = self.get_recent_events(count=20)  # Increased from 10 to 20
        if recent_events:
            sections.append("\n## Recent Events")
            for event in recent_events:
                sections.append(event.to_prompt_line())
        
        # === Section 5: Historical Summaries (Warm stage, ~500 tokens) ===
        summaries = self.get_summaries()
        if summaries:
            sections.append("\n## Earlier Today")
            for summary in summaries[-5:]:  # Increased from 3 to 5
                sections.append(summary.to_prompt_line())
        
        # === Section 6: Archived Chapters (Cold stage pointers) ===
        indices = [node for node in self.saga if isinstance(node, IndexNode)]
        if indices:
            sections.append("\n## Session History")
            for idx in indices[-3:]:  # Last 3 chapters only
                sections.append(idx.to_prompt_line())
        
        return "\n".join(sections)


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_default_psyche(
    openness: float = 0.5,
    conscientiousness: float = 0.5,
    extraversion: float = 0.5,
    agreeableness: float = 0.5,
    neuroticism: float = 0.5,
    resilience: float = 0.5,
) -> PsycheNode:
    """Create a PsycheNode with specified base personality traits."""
    base_traits = BigFiveTraits(
        openness=openness,
        conscientiousness=conscientiousness,
        extraversion=extraversion,
        agreeableness=agreeableness,
        neuroticism=neuroticism,
    )
    
    base = BasePersonality(base_big_five=base_traits, resilience=resilience)
    current = CurrentState(current_big_five=base_traits.model_copy())
    
    # Add default defense mechanisms based on personality
    defenses = DefenseRegistry()
    
    # High neuroticism -> more likely to use Projection
    if neuroticism > 0.6:
        defenses.add_mechanism(DefenseMechanism.PROJECTION, stress_threshold=60.0)
    
    # High conscientiousness -> tends toward Rationalization
    if conscientiousness > 0.6:
        defenses.add_mechanism(DefenseMechanism.RATIONALIZATION, stress_threshold=70.0)
    
    # Low agreeableness -> might use Displacement
    if agreeableness < 0.4:
        defenses.add_mechanism(DefenseMechanism.DISPLACEMENT, stress_threshold=75.0)
    
    # Default fallback mechanisms
    defenses.add_mechanism(DefenseMechanism.DENIAL, stress_threshold=85.0)
    defenses.add_mechanism(DefenseMechanism.REPRESSION, stress_threshold=90.0)
    
    return PsycheNode(base=base, current=current, defenses=defenses)


def create_memory_tree(
    agent_name: str,
    psyche: Optional[PsycheNode] = None,
    root: Optional[RootNode] = None,
) -> MemoryTree:
    """Create a new MemoryTree for an agent."""
    return MemoryTree(
        root=root or RootNode(name=agent_name),
        agent_name=agent_name,
        psyche=psyche or create_default_psyche(),
    )
