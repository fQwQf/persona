"""
Memory Listener: Stream processor that updates the Ego-Tree.

Research Note: This module implements the "Accordion" compression mechanism.
The key insight is that narrative continuity (knowing WHAT happened) is more
important than event fidelity (knowing EXACTLY what was said). By compressing
old events into summaries, we:
1. Prevent context explosion (infinite stream → finite tokens)
2. Preserve narrative arc (summaries maintain emotional flow)
3. Enable deep retrieval only when needed (vector_id for cold storage)

This is fundamentally different from RAG, which either:
- Truncates context (loses continuity)
- Retrieves blindly (loses narrative priority)
"""

from __future__ import annotations
import json
from datetime import datetime
from typing import Callable, List, Optional, Protocol
from uuid import uuid4

from schema import (
    MemoryTree,
    RawEventNode,
    SummaryNode,
    IndexNode,
    SagaNode,
    EmotionalValence,
)
from tree_manager import TreeManager
from psych_engine import (
    PsychEngine,
    EventClassification,
    parse_llm_classification,
)
from prompts.listener_prompts import (
    format_fold_prompt,
    format_classify_prompt,
    format_chapter_title_prompt,
)


# =============================================================================
# LLM INTERFACE PROTOCOL
# =============================================================================

class LLMInterface(Protocol):
    """Protocol for LLM backends (Ollama, etc.)."""
    
    def generate(self, prompt: str) -> str:
        """Generate a response from the LLM."""
        ...


class MockLLM:
    """Mock LLM for testing without actual model calls."""
    
    def generate(self, prompt: str) -> str:
        """Return mock responses based on prompt content."""
        prompt_lower = prompt.lower()
        
        if "summarize" in prompt_lower or "summary" in prompt_lower:
            # Extract event count and time info if available
            return "The agent experienced a series of interactions including chat conversations and emotional events during this period."
        
        elif "classify" in prompt_lower or "impact" in prompt_lower:
            # Detect sentiment from event content to return appropriate classification
            # Keywords for negative events
            negative_major = ["game over", "lost", "died", "fail", "troll", "suck", "hate"]
            negative_minor = ["error", "mistake", "oops", "sorry"]
            # Keywords for positive events
            positive_major = ["donated", "donation", "$", "love", "amazing", "incredible", "won"]
            positive_minor = ["thanks", "good", "nice", "cool", "praise", "loving"]
            
            # Check for negative major events
            for keyword in negative_major:
                if keyword in prompt_lower:
                    return '{"impact_level": "MAJOR_SETBACK", "valence": "NEGATIVE", "primary_trait_affected": "neuroticism", "triggers_defense": true}'
            
            # Check for negative minor events
            for keyword in negative_minor:
                if keyword in prompt_lower:
                    return '{"impact_level": "MINOR_SETBACK", "valence": "NEGATIVE", "primary_trait_affected": "neuroticism", "triggers_defense": false}'
            
            # Check for positive major events
            for keyword in positive_major:
                if keyword in prompt_lower:
                    return '{"impact_level": "MAJOR_BOOST", "valence": "POSITIVE", "primary_trait_affected": "extraversion", "triggers_defense": false}'
            
            # Check for positive minor events
            for keyword in positive_minor:
                if keyword in prompt_lower:
                    return '{"impact_level": "MINOR_BOOST", "valence": "POSITIVE", "primary_trait_affected": "extraversion", "triggers_defense": false}'
            
            # Default to neutral
            return '{"impact_level": "NEUTRAL", "valence": "NEUTRAL", "primary_trait_affected": "neuroticism", "triggers_defense": false}'
        
        elif "chapter" in prompt_lower or "title" in prompt_lower:
            return "Chapter X: A Time of Change"
        
        return "Mock response"


# =============================================================================
# COLD STORAGE INTERFACE
# =============================================================================

class ColdStorageInterface(Protocol):
    """Protocol for cold storage backends (ChromaDB, etc.)."""
    
    def store(self, text: str, metadata: dict) -> str:
        """Store text and return a vector_id."""
        ...
    
    def retrieve(self, vector_id: str) -> Optional[str]:
        """Retrieve text by vector_id."""
        ...


class MockColdStorage:
    """Mock cold storage for testing."""
    
    def __init__(self):
        self._store: dict = {}
    
    def store(self, text: str, metadata: dict) -> str:
        vector_id = f"vec_{uuid4().hex[:8]}"
        self._store[vector_id] = {"text": text, "metadata": metadata}
        return vector_id
    
    def retrieve(self, vector_id: str) -> Optional[str]:
        entry = self._store.get(vector_id)
        return entry["text"] if entry else None


class TransformersMemLLM:
    """
    Real LLM for memory operations using Transformers.
    
    Research Note: Uses the 0.6B reflex model for classification/summarization.
    This is lightweight enough for real-time processing while still providing
    intelligent responses.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        use_modelscope: bool = False,
    ):
        self.model_name = model_name
        self.use_modelscope = use_modelscope
        self._model = None
        self._tokenizer = None
    
    def _ensure_loaded(self):
        """Lazy load model and tokenizer."""
        if self._model is not None:
            return
        
        try:
            from unsloth import FastLanguageModel
            from model_utils import get_model_path
        except ImportError:
            raise ImportError("Install unsloth: pip install unsloth")
        
        print(f"Loading MemListener LLM: {self.model_name}")
        
        model_path = get_model_path(self.model_name, self.use_modelscope)
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        
        FastLanguageModel.for_inference(model)
        
        self._model = model
        self._tokenizer = tokenizer
    
    def generate(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate a response from the LLM."""
        self._ensure_loaded()
        
        # Use chat template for Qwen3
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self._model.device)
        
        outputs = self._model.generate(
            input_ids=inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
        )
        
        response = self._tokenizer.decode(
            outputs[0][inputs.shape[1]:],
            skip_special_tokens=True
        ).strip()
        
        return response


# =============================================================================
# MEMORY LISTENER
# =============================================================================

# =============================================================================
# TOKEN BUDGET CONSTANTS
# =============================================================================

# Research Note: These thresholds are tunable hyperparameters.
# They control when the Accordion contracts.
# Target tree size: 2k-3k tokens (steady state)

# Lifecycle thresholds
MAX_RAW_NODES = 20       # Fresh stage: fold when exceeds this
MAX_SUMMARY_NODES = 10   # Warm stage: archive when exceeds this

# Token budget allocation
TOKEN_BUDGET = {
    "root": 500,      # Core identity (static)
    "psych": 300,     # Current state (dynamic)
    "agenda": 500,    # Live context
    "saga": 1500,     # Episodic history (elastic)
}
MAX_TREE_TOKENS = 3000


class MemListener:
    """
    Stream processor that updates the Memory Tree.
    
    Research Note: The MemListener is the "sensory cortex" of the agent.
    It receives raw input events and:
    1. Classifies their psychological impact (via LLM → PsychEngine)
    2. Updates the CurrentState (rubber band stretch)
    3. Manages memory compression (accordion fold)
    4. Archives old summaries (cold storage)
    
    This creates a continuous pipeline from raw experience to
    context-optimized memory, without manual intervention.
    """
    
    def __init__(
        self,
        tree_manager: TreeManager,
        llm: Optional[LLMInterface] = None,
        cold_storage: Optional[ColdStorageInterface] = None,
        psych_engine: Optional[PsychEngine] = None,
        max_raw_nodes: int = MAX_RAW_NODES,
        max_summary_nodes: int = MAX_SUMMARY_NODES,
        auto_classify: bool = True,
        auto_compress: bool = True,
    ):
        """
        Initialize the MemListener.
        
        Args:
            tree_manager: The TreeManager to update
            llm: LLM backend for classification/summarization
            cold_storage: Cold storage backend for archiving
            psych_engine: Engine for psychological state updates
            max_raw_nodes: Threshold for accordion folding
            max_summary_nodes: Threshold for cold archiving
            auto_classify: Whether to auto-classify events for psych impact
            auto_compress: Whether to auto-compress when thresholds reached
        """
        self.tree_manager = tree_manager
        self.llm = llm or MockLLM()
        self.cold_storage = cold_storage or MockColdStorage()
        self.psych_engine = psych_engine or PsychEngine()
        
        self.max_raw_nodes = max_raw_nodes
        self.max_summary_nodes = max_summary_nodes
        self.auto_classify = auto_classify
        self.auto_compress = auto_compress
        
        # Track compression stats
        self._fold_count = 0
        self._archive_count = 0
        self._chapter_counter = 0
    
    # =========================================================================
    # MAIN EVENT PROCESSING
    # =========================================================================
    
    def process_event(
        self,
        content: str,
        emotional_valence: Optional[EmotionalValence] = None,
        importance_score: float = 0.5,
        tags: Optional[List[str]] = None,
        skip_classification: bool = False,
    ) -> RawEventNode:
        """
        Process a new event and update the tree.
        
        Research Note: This is the main entry point for new events.
        The pipeline is:
        1. Create RawEventNode
        2. Classify psychological impact (if enabled)
        3. Update CurrentState via PsychEngine
        4. Add to saga
        5. Check compression thresholds
        
        Args:
            content: The event text
            emotional_valence: Optional pre-classified valence
            importance_score: 0.0-1.0 importance
            tags: Optional categorization tags
            skip_classification: Skip LLM classification
            
        Returns:
            The created RawEventNode
        """
        # Step 1: Classify if needed
        classification = None
        if self.auto_classify and not skip_classification:
            classification = self._classify_event(content)
            
            # Derive valence from classification if not provided
            if emotional_valence is None:
                emotional_valence = self._valence_from_classification(classification)
        
        # Step 2: Create event node
        event = RawEventNode(
            id=str(uuid4()),
            timestamp=datetime.now(),
            content=content,
            emotional_valence=emotional_valence or EmotionalValence.NEUTRAL,
            importance_score=importance_score,
            tags=tags or [],
        )
        
        # Step 3: Update psychological state
        if classification:
            new_state = self.psych_engine.apply_event(
                self.tree_manager.tree.psyche,
                classification
            )
            self.tree_manager.tree.psyche.current = new_state
        
        # Step 4: Add to saga
        self.tree_manager.tree.saga.append(event)
        
        # Step 5: Check compression
        if self.auto_compress:
            self._check_and_fold()
            self._check_and_archive()
        
        return event
    
    def process_interaction(
        self,
        user_message: str,
        agent_response: str,
        importance_score: float = 0.5,
    ) -> tuple[RawEventNode, RawEventNode]:
        """
        Convenience method for user-agent interaction pairs.
        
        Research Note: Keeping interactions paired helps maintain
        conversational context in summaries.
        """
        user_event = self.process_event(
            content=f"User: {user_message}",
            importance_score=importance_score,
            tags=["user_message"],
        )
        
        agent_event = self.process_event(
            content=f"Agent: {agent_response}",
            importance_score=importance_score,
            tags=["agent_response"],
            skip_classification=True,  # Don't classify our own response
        )
        
        return user_event, agent_event
    
    def tick_recovery(self, time_units: float = 1.0) -> None:
        """
        Apply psychological recovery (rubber band snap-back).
        
        Should be called periodically (e.g., every N seconds of calm).
        """
        new_state = self.psych_engine.apply_snap_back(
            self.tree_manager.tree.psyche,
            time_units=time_units,
        )
        self.tree_manager.tree.psyche.current = new_state
    
    # =========================================================================
    # ACCORDION COMPRESSION
    # =========================================================================
    
    def _check_and_fold(self) -> Optional[SummaryNode]:
        """
        Check if folding is needed and perform it.
        
        Research Note: This is the "contraction" phase of the Accordion.
        When raw events exceed the threshold, we:
        1. Select the OLDER HALF of events for folding (not all)
        2. Call LLM to generate a narrative summary
        3. ATOMIC: Delete raw events, add summary node
        
        The atomic operation is crucial - we never lose events.
        Folding only half preserves recent context while managing memory.
        
        Returns:
            The created SummaryNode, or None if no folding needed
        """
        # Count raw events
        raw_events = self._get_raw_events()
        
        if len(raw_events) <= self.max_raw_nodes:
            return None
        
        # Select older HALF of events to fold (not all)
        # This preserves more recent context
        num_to_fold = max(len(raw_events) // 2, 3)  # At least 3 events per fold
        num_to_fold = min(num_to_fold, len(raw_events) - 1)  # Keep at least 1 event
        events_to_fold = raw_events[:num_to_fold]
        
        # Generate summary via LLM
        summary_text = self._generate_summary(events_to_fold)
        
        # Calculate aggregate importance
        avg_importance = sum(e.importance_score for e in events_to_fold) / len(events_to_fold)
        key_emotions = list(set(e.emotional_valence for e in events_to_fold))
        
        # Create summary node
        summary = SummaryNode(
            id=str(uuid4()),
            time_range_start=events_to_fold[0].timestamp,
            time_range_end=events_to_fold[-1].timestamp,
            summary_text=summary_text,
            event_count=len(events_to_fold),
            key_emotions=key_emotions,
            importance_score=avg_importance,
            vector_id=None,  # Not archived yet
        )
        
        # ATOMIC OPERATION: Delete raw, add summary
        self._atomic_fold(events_to_fold, summary)
        
        self._fold_count += 1
        return summary
    
    def _atomic_fold(
        self, 
        events_to_remove: List[RawEventNode], 
        summary_to_add: SummaryNode
    ) -> None:
        """
        Atomically remove raw events and add summary.
        
        Research Note: Atomicity is crucial for data integrity.
        We find the position of the first event being removed,
        remove all marked events, then insert the summary at
        that position. This preserves chronological order.
        """
        saga = self.tree_manager.tree.saga
        
        # Find indices to remove (by id)
        ids_to_remove = {e.id for e in events_to_remove}
        indices_to_remove = [
            i for i, node in enumerate(saga) 
            if isinstance(node, RawEventNode) and node.id in ids_to_remove
        ]
        
        if not indices_to_remove:
            return
        
        # Insert position is where first event was
        insert_position = indices_to_remove[0]
        
        # Remove in reverse order to preserve indices
        for idx in sorted(indices_to_remove, reverse=True):
            saga.pop(idx)
        
        # Insert summary at the original position
        saga.insert(insert_position, summary_to_add)
    
    def _check_and_archive(self) -> Optional[IndexNode]:
        """
        Check if archiving is needed and perform it.
        
        Research Note: When summaries exceed the threshold, we:
        1. Select the oldest summary for archiving
        2. Push it to cold storage (ChromaDB)
        3. Replace it with a lightweight IndexNode
        
        IndexNodes are minimal: just a chapter title and vector_id.
        This is the deepest "contraction" of the Accordion.
        
        Returns:
            The created IndexNode, or None if no archiving needed
        """
        # Count summary nodes
        summaries = self._get_summaries()
        
        if len(summaries) <= self.max_summary_nodes:
            return None
        
        # Select oldest summary to archive
        oldest = summaries[0]
        
        # Generate chapter title
        chapter_title = self._generate_chapter_title(oldest)
        
        # Store in cold storage
        metadata = {
            "time_range_start": oldest.time_range_start.isoformat(),
            "time_range_end": oldest.time_range_end.isoformat(),
            "event_count": oldest.event_count,
            "emotions": [e.value for e in oldest.key_emotions],
        }
        vector_id = self.cold_storage.store(oldest.summary_text, metadata)
        
        # Create index node
        index_node = IndexNode(
            id=str(uuid4()),
            chapter_title=chapter_title,
            vector_id=vector_id,
            time_range_start=oldest.time_range_start,
            time_range_end=oldest.time_range_end,
            event_count=oldest.event_count,
        )
        
        # Replace summary with index
        self._replace_summary_with_index(oldest, index_node)
        
        self._archive_count += 1
        self._chapter_counter += 1
        
        return index_node
    
    def _replace_summary_with_index(
        self, 
        summary: SummaryNode, 
        index_node: IndexNode
    ) -> None:
        """Replace a summary node with its index pointer."""
        saga = self.tree_manager.tree.saga
        
        for i, node in enumerate(saga):
            if isinstance(node, SummaryNode) and node.id == summary.id:
                saga[i] = index_node
                return
    
    # =========================================================================
    # LLM INTERACTIONS
    # =========================================================================
    
    def _classify_event(self, content: str) -> EventClassification:
        """
        Classify an event's psychological impact via LLM.
        
        Research Note: The LLM only outputs CATEGORIES, not numbers.
        This is intentional - see PsychEngine for the rationale.
        """
        psyche = self.tree_manager.tree.psyche
        big_five = psyche.current.current_big_five.to_dict()
        
        prompt = format_classify_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            event_content=content,
            stress=psyche.current.stress_meter,
            big_five=big_five,
        )
        
        response = self.llm.generate(prompt)
        return parse_llm_classification(response)
    
    def _generate_summary(self, events: List[RawEventNode]) -> str:
        """
        Generate a narrative summary of events via LLM.
        
        Research Note: The summary preserves NARRATIVE ARC, not just facts.
        This is crucial for maintaining the agent's sense of "story".
        """
        if not events:
            return "No events to summarize."
        
        prompt = format_fold_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            events=events,
            time_start=events[0].timestamp.strftime("%H:%M"),
            time_end=events[-1].timestamp.strftime("%H:%M"),
        )
        
        return self.llm.generate(prompt)
    
    def _generate_chapter_title(self, summary: SummaryNode) -> str:
        """
        Generate a chapter title for archived content.
        
        Research Note: Chapter titles provide at-a-glance context
        for what happened in that period, without consuming tokens
        on the full summary text.
        """
        self._chapter_counter += 1
        
        prompt = format_chapter_title_prompt(summary.summary_text)
        title = self.llm.generate(prompt).strip()
        
        # Ensure it has chapter number
        if not title.lower().startswith("chapter"):
            title = f"Chapter {self._chapter_counter}: {title}"
        
        return title
    
    def _valence_from_classification(
        self, 
        classification: EventClassification
    ) -> EmotionalValence:
        """Map classification valence to EmotionalValence enum."""
        from psych_engine import Valence, ImpactLevel
        
        # Combine valence and impact for more nuanced mapping
        if classification.valence == Valence.POSITIVE:
            if classification.impact_level in [ImpactLevel.MAJOR_BOOST]:
                return EmotionalValence.VERY_POSITIVE
            return EmotionalValence.POSITIVE
        elif classification.valence == Valence.NEGATIVE:
            if classification.impact_level in [ImpactLevel.MAJOR_SETBACK]:
                return EmotionalValence.VERY_NEGATIVE
            return EmotionalValence.NEGATIVE
        return EmotionalValence.NEUTRAL
    
    # =========================================================================
    # HELPERS
    # =========================================================================
    
    def _get_raw_events(self) -> List[RawEventNode]:
        """Get all raw events from saga."""
        return [
            node for node in self.tree_manager.tree.saga 
            if isinstance(node, RawEventNode)
        ]
    
    def _get_summaries(self) -> List[SummaryNode]:
        """Get all summary nodes from saga."""
        return [
            node for node in self.tree_manager.tree.saga 
            if isinstance(node, SummaryNode)
        ]
    
    def _get_indices(self) -> List[IndexNode]:
        """Get all index nodes from saga."""
        return [
            node for node in self.tree_manager.tree.saga 
            if isinstance(node, IndexNode)
        ]
    
    def get_stats(self) -> dict:
        """Get listener statistics."""
        return {
            "raw_events": len(self._get_raw_events()),
            "summaries": len(self._get_summaries()),
            "archived_chapters": len(self._get_indices()),
            "total_folds": self._fold_count,
            "total_archives": self._archive_count,
        }
    
    def get_context(self, max_tokens: int = 2000) -> str:
        """Get LLM-ready context from the tree."""
        return self.tree_manager.tree.to_prompt_context(max_tokens=max_tokens)
