"""
Ego-Tree Manager: Orchestrates the Memory Tree lifecycle.

Research Note: This manager implements the core mechanics that distinguish
Ego-Tree from static persona systems:

1. RUBBER BAND DYNAMICS: apply_stress() stretches the elastic CurrentState,
   while tick_recovery() pulls it back toward the BasePersonality anchor.
   This creates natural emotional arcs without manual scripting.

2. ACCORDION COMPRESSION: compress_saga() automatically folds old RawEventNodes
   into SummaryNodes, preventing context explosion while preserving narrative
   continuity. Unlike blind truncation, this maintains the story arc.

3. INTENT-DRIVEN STATE: The manager knows when defense mechanisms are active,
   allowing higher-level systems to bias memory retrieval accordingly.
"""

from __future__ import annotations
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
from uuid import uuid4

from schema import (
    MemoryTree,
    PsycheNode,
    RawEventNode,
    SummaryNode,
    SagaNode,
    EmotionalValence,
    BigFiveTraits,
    DefenseMechanism,
    create_memory_tree,
    create_default_psyche,
)


class TreeManager:
    """
    Manages the lifecycle and state transitions of a MemoryTree.
    
    Research Note: This class is the "metabolism" of the agent's mind.
    It handles the continuous processes that keep the agent psychologically
    coherent over time: stress accumulation/decay, memory compression,
    and personality drift tracking.
    """
    
    def __init__(
        self, 
        tree: Optional[MemoryTree] = None,
        compression_threshold: int = 20,
        compression_ratio: int = 5,
    ):
        """
        Initialize the TreeManager.
        
        Args:
            tree: Existing MemoryTree to manage, or None to create new
            compression_threshold: Number of raw events before compression triggers
            compression_ratio: Number of raw events folded into one summary
        """
        self.tree = tree or create_memory_tree(agent_name="DefaultAgent")
        self.compression_threshold = compression_threshold
        self.compression_ratio = compression_ratio
        
        # Research Note: Track compression history for debugging/analysis
        self._compression_history: List[Tuple[datetime, int]] = []
    
    # =========================================================================
    # EVENT MANAGEMENT
    # =========================================================================
    
    def add_event(
        self,
        content: str,
        emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL,
        importance_score: float = 0.5,
        tags: Optional[List[str]] = None,
        auto_compress: bool = True,
    ) -> RawEventNode:
        """
        Add a new event to the saga.
        
        Research Note: Every event is initially stored at full fidelity.
        The Accordion structure only compresses when the saga grows too long,
        ensuring recent events are ALWAYS immediately accessible without
        retrieval latency. This is a key advantage over pure RAG systems.
        
        Args:
            content: The event text
            emotional_valence: Emotional coloring of the event
            importance_score: 0.0-1.0, affects compression priority
            tags: Optional categorization tags
            auto_compress: Whether to trigger compression check after adding
            
        Returns:
            The created RawEventNode
        """
        event = RawEventNode(
            id=str(uuid4()),
            timestamp=datetime.now(),
            content=content,
            emotional_valence=emotional_valence,
            importance_score=importance_score,
            tags=tags or [],
        )
        
        self.tree.saga.append(event)
        
        # Check if compression is needed
        if auto_compress:
            self._maybe_compress()
        
        return event
    
    def add_interaction(
        self,
        user_message: str,
        agent_response: str,
        emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL,
        importance_score: float = 0.5,
    ) -> Tuple[RawEventNode, RawEventNode]:
        """
        Convenience method to add a user-agent interaction pair.
        
        Research Note: Keeping interactions as paired events preserves
        conversational context better than interleaving with system events.
        """
        user_event = self.add_event(
            content=f"User: {user_message}",
            emotional_valence=emotional_valence,
            importance_score=importance_score,
            tags=["user_message"],
            auto_compress=False,  # Defer compression
        )
        
        agent_event = self.add_event(
            content=f"Agent: {agent_response}",
            emotional_valence=emotional_valence,
            importance_score=importance_score,
            tags=["agent_response"],
            auto_compress=True,  # Check compression after both added
        )
        
        return user_event, agent_event
    
    # =========================================================================
    # PSYCHOLOGICAL DYNAMICS: The Rubber Band
    # =========================================================================
    
    def apply_stress(
        self,
        stress_delta: float,
        sanity_delta: float = 0.0,
        personality_perturbation: Optional[dict] = None,
    ) -> None:
        """
        Apply stress/strain to the agent's psychological state.
        
        Research Note: This "stretches" the rubber band. The CurrentState
        moves away from BasePersonality. The further it stretches, the
        stronger the pull back (modulated by resilience). This creates
        naturalistic emotional arcs without scripting.
        
        Args:
            stress_delta: Change in stress (positive = more stressed)
            sanity_delta: Change in sanity (negative = less stable)
            personality_perturbation: Optional dict of trait deltas
                e.g., {"neuroticism": 0.1} to temporarily increase N
        """
        current = self.tree.psyche.current
        
        # Update stress and sanity with clamping
        new_stress = max(0.0, min(100.0, current.stress_meter + stress_delta))
        new_sanity = max(0.0, min(100.0, current.sanity + sanity_delta))
        
        # Apply personality perturbation if provided
        if personality_perturbation:
            new_traits = current.current_big_five.model_copy()
            for trait, delta in personality_perturbation.items():
                if hasattr(new_traits, trait):
                    old_val = getattr(new_traits, trait)
                    new_val = max(0.0, min(1.0, old_val + delta))
                    setattr(new_traits, trait, new_val)
            
            self.tree.psyche.current = current.model_copy(update={
                "stress_meter": new_stress,
                "sanity": new_sanity,
                "current_big_five": new_traits,
            })
        else:
            self.tree.psyche.current = current.model_copy(update={
                "stress_meter": new_stress,
                "sanity": new_sanity,
            })
    
    def tick_recovery(self, time_units: float = 1.0) -> float:
        """
        Process natural recovery toward baseline.
        
        Research Note: This is the "snap back" of the rubber band.
        Called periodically (e.g., every N seconds or after calm interactions),
        it moves CurrentState back toward BasePersonality. The rate is
        controlled by the resilience parameter, modeling individual differences
        in emotional regulation capacity.
        
        Args:
            time_units: How much "time" has passed (affects recovery amount)
            
        Returns:
            The amount of personality drift remaining after recovery
        """
        base = self.tree.psyche.base
        current = self.tree.psyche.current
        
        # Calculate recovery rate (higher resilience = faster recovery)
        recovery_rate = base.resilience * 0.1 * time_units
        
        # Recover stress (decay toward 0)
        stress_recovery = min(current.stress_meter, recovery_rate * 20)
        new_stress = current.stress_meter - stress_recovery
        
        # Recover sanity (move toward 100)
        sanity_recovery = min(100 - current.sanity, recovery_rate * 10)
        new_sanity = current.sanity + sanity_recovery
        
        # Recover personality toward base
        base_traits = base.base_big_five
        current_traits = current.current_big_five
        new_traits_dict = {}
        
        for trait in ["openness", "conscientiousness", "extraversion", 
                      "agreeableness", "neuroticism"]:
            base_val = getattr(base_traits, trait)
            current_val = getattr(current_traits, trait)
            
            # Move toward base by recovery_rate
            if current_val > base_val:
                new_val = max(base_val, current_val - recovery_rate)
            else:
                new_val = min(base_val, current_val + recovery_rate)
            new_traits_dict[trait] = new_val
        
        new_big_five = BigFiveTraits(**new_traits_dict)
        
        self.tree.psyche.current = current.model_copy(update={
            "stress_meter": new_stress,
            "sanity": new_sanity,
            "current_big_five": new_big_five,
        })
        
        return self.tree.psyche.get_personality_drift()
    
    def get_active_defenses(self) -> List[DefenseMechanism]:
        """Return currently triggered defense mechanisms."""
        return self.tree.psyche.get_active_defenses()
    
    def is_in_crisis(self, stress_threshold: float = 80.0, sanity_threshold: float = 20.0) -> bool:
        """
        Check if the agent is in psychological crisis.
        
        Research Note: Crisis mode could trigger special behaviors like
        seeking help, refusing to continue, or activating emergency protocols.
        """
        current = self.tree.psyche.current
        return current.stress_meter >= stress_threshold or current.sanity <= sanity_threshold
    
    # =========================================================================
    # MEMORY COMPRESSION: The Accordion
    # =========================================================================
    
    def _maybe_compress(self) -> bool:
        """
        Check if compression is needed and perform it.
        
        Returns:
            True if compression was performed
        """
        raw_count = len(self.tree.get_recent_events(count=1000))  # Get all raw
        
        if raw_count >= self.compression_threshold:
            self.compress_saga()
            return True
        return False
    
    def compress_saga(self, force: bool = False) -> Optional[SummaryNode]:
        """
        Fold oldest raw events into a summary node.
        
        Research Note: This is the "contraction" phase of the Accordion.
        Unlike simple truncation (which loses information) or pure RAG
        (which loses narrative flow), compression preserves the STORY
        while reducing token count. The summary includes emotional arc
        and key moments, maintaining psychological coherence.
        
        Args:
            force: If True, compress even if below threshold
            
        Returns:
            The created SummaryNode, or None if compression wasn't performed
        """
        raw_events = [
            (i, node) for i, node in enumerate(self.tree.saga) 
            if isinstance(node, RawEventNode)
        ]
        
        if len(raw_events) < self.compression_ratio and not force:
            return None
        
        # Select oldest events for compression
        events_to_compress = raw_events[:self.compression_ratio]
        if not events_to_compress:
            return None
        
        indices, nodes = zip(*events_to_compress)
        
        # Create summary
        summary_text = self._generate_summary(list(nodes))
        key_emotions = list(set(node.emotional_valence for node in nodes))
        avg_importance = sum(node.importance_score for node in nodes) / len(nodes)
        
        summary = SummaryNode(
            id=str(uuid4()),
            time_range_start=nodes[0].timestamp,
            time_range_end=nodes[-1].timestamp,
            summary_text=summary_text,
            event_count=len(nodes),
            key_emotions=key_emotions,
            importance_score=avg_importance,
            vector_id=None,  # Will be set if pushed to cold storage
        )
        
        # Remove compressed events and insert summary at the right position
        # We insert the summary where the first compressed event was
        insert_position = indices[0]
        
        # Remove events in reverse order to maintain indices
        for idx in sorted(indices, reverse=True):
            self.tree.saga.pop(idx)
        
        # Insert summary
        self.tree.saga.insert(insert_position, summary)
        
        # Track compression
        self._compression_history.append((datetime.now(), len(nodes)))
        
        return summary
    
    def _generate_summary(self, events: List[RawEventNode]) -> str:
        """
        Generate a summary of multiple events.
        
        Research Note: In a full implementation, this would use an LLM
        to create a narrative summary. For now, we use a simple
        concatenation approach. The key insight is that summaries
        should preserve NARRATIVE ARC, not just facts.
        
        TODO: Replace with LLM-based summarization in production.
        """
        if not events:
            return "No events to summarize."
        
        # Extract key information
        event_texts = [e.content for e in events]
        emotions = [e.emotional_valence.value for e in events]
        
        # Simple summary: first and last event with emotional arc
        first = event_texts[0][:100]
        last = event_texts[-1][:100] if len(event_texts) > 1 else ""
        
        emotion_flow = " → ".join(dict.fromkeys(emotions))  # Unique, ordered
        
        if last:
            return f"{first}... ({emotion_flow}) ...{last}"
        return f"{first} ({emotion_flow})"
    
    def archive_to_cold_storage(
        self, 
        summary: SummaryNode,
        vector_store_callback: callable,
    ) -> str:
        """
        Push a summary to ChromaDB cold storage.
        
        Research Note: Cold storage is for DEEP ARCHIVAL ONLY.
        The Ego-Tree philosophy is to keep the active narrative in
        context, using cold storage only for events that have been
        summarized AND are old enough to be safely archived.
        
        Args:
            summary: The SummaryNode to archive
            vector_store_callback: Function that takes text and returns vector_id
            
        Returns:
            The vector_id assigned by cold storage
        """
        vector_id = vector_store_callback(summary.summary_text)
        summary.vector_id = vector_id
        return vector_id
    
    # =========================================================================
    # AGENDA MANAGEMENT
    # =========================================================================
    
    def set_goal(self, goal: str) -> None:
        """Set the agent's current primary goal."""
        self.tree.agenda.current_goal = goal
    
    def add_task(self, task: str) -> None:
        """Add a task to the queue."""
        self.tree.agenda.push_task(task)
    
    def complete_task(self) -> Optional[str]:
        """Pop and return the next task from the queue."""
        return self.tree.agenda.pop_task()
    
    # =========================================================================
    # SERIALIZATION
    # =========================================================================
    
    def get_context(self, max_tokens: int = 2000) -> str:
        """
        Get the LLM-ready context string.
        
        Research Note: This is the primary interface for System 2.
        The context is pre-prioritized to put CurrentState and recent
        events first, ensuring the LLM "feels" the agent's current
        emotional state before processing history.
        """
        return self.tree.to_prompt_context(max_tokens=max_tokens)
    
    def get_state_snapshot(self) -> dict:
        """
        Get a snapshot of the current psychological state.
        
        Useful for logging, debugging, or triggering external systems.
        """
        current = self.tree.psyche.current
        return {
            "stress": current.stress_meter,
            "sanity": current.sanity,
            "big_five": current.current_big_five.to_dict(),
            "drift": self.tree.psyche.get_personality_drift(),
            "active_defenses": [d.value for d in self.get_active_defenses()],
            "raw_event_count": len(self.tree.get_recent_events(count=1000)),
            "summary_count": len(self.tree.get_summaries()),
        }
    
    def save_to_json(self, filepath: str) -> None:
        """Save the tree to a JSON file."""
        import json
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.tree.model_dump(mode="json"), f, indent=2, default=str)
    
    @classmethod
    def load_from_json(cls, filepath: str) -> "TreeManager":
        """Load a tree from a JSON file."""
        import json
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tree = MemoryTree.model_validate(data)
        return cls(tree=tree)


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_manager_for_character(
    name: str,
    openness: float = 0.5,
    conscientiousness: float = 0.5,
    extraversion: float = 0.5,
    agreeableness: float = 0.5,
    neuroticism: float = 0.5,
    resilience: float = 0.5,
) -> TreeManager:
    """
    Create a TreeManager with a custom character profile.
    
    Research Note: This is the entry point for creating a new agent.
    The personality parameters determine not just response style but
    also which defense mechanisms are available and how quickly the
    agent recovers from stress.
    """
    psyche = create_default_psyche(
        openness=openness,
        conscientiousness=conscientiousness,
        extraversion=extraversion,
        agreeableness=agreeableness,
        neuroticism=neuroticism,
        resilience=resilience,
    )
    tree = create_memory_tree(agent_name=name, psyche=psyche)
    return TreeManager(tree=tree)
