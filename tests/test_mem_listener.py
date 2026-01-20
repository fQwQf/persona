"""
Tests for MemListener and PsychEngine (Stage 2).

Validates:
1. Accordion compression (fold at threshold, archive at threshold)
2. Deterministic psychological updates
3. Rubber band snap-back dynamics
"""

import pytest
from datetime import datetime, timedelta

from schema import (
    RawEventNode,
    SummaryNode,
    IndexNode,
    EmotionalValence,
    create_memory_tree,
)
from tree_manager import TreeManager, create_manager_for_character
from psych_engine import (
    PsychEngine,
    EventClassification,
    ImpactLevel,
    Valence,
    AffectedTrait,
    parse_llm_classification,
    STRESS_DELTAS,
    TRAIT_DELTAS,
)
from mem_listener import MemListener, MockLLM, MockColdStorage


# =============================================================================
# PSYCH ENGINE TESTS
# =============================================================================

class TestEventClassification:
    """Test event classification parsing."""
    
    def test_from_dict(self):
        data = {
            "impact_level": "MAJOR_SETBACK",
            "valence": "NEGATIVE",
            "primary_trait_affected": "neuroticism",
            "triggers_defense": True,
        }
        classification = EventClassification.from_dict(data)
        
        assert classification.impact_level == ImpactLevel.MAJOR_SETBACK
        assert classification.valence == Valence.NEGATIVE
        assert classification.primary_trait_affected == AffectedTrait.NEUROTICISM
        assert classification.triggers_defense is True
    
    def test_neutral_fallback(self):
        classification = EventClassification.neutral()
        assert classification.impact_level == ImpactLevel.NEUTRAL
        assert classification.valence == Valence.NEUTRAL
    
    def test_parse_llm_output_valid(self):
        llm_output = '''Here's my analysis:
        {"impact_level": "MINOR_BOOST", "valence": "POSITIVE", "primary_trait_affected": "extraversion", "triggers_defense": false}
        '''
        classification = parse_llm_classification(llm_output)
        assert classification.impact_level == ImpactLevel.MINOR_BOOST
        assert classification.valence == Valence.POSITIVE
    
    def test_parse_llm_output_invalid(self):
        llm_output = "This is not valid JSON at all"
        classification = parse_llm_classification(llm_output)
        # Should fall back to neutral
        assert classification.impact_level == ImpactLevel.NEUTRAL


class TestPsychEngine:
    """Test deterministic psychological updates."""
    
    def test_compute_deltas_major_setback(self):
        engine = PsychEngine()
        classification = EventClassification(
            impact_level=ImpactLevel.MAJOR_SETBACK,
            valence=Valence.NEGATIVE,
            primary_trait_affected=AffectedTrait.NEUROTICISM,
            triggers_defense=False,
        )
        
        deltas = engine.compute_deltas(classification)
        
        # Major setback should increase stress by 20
        assert deltas["stress_delta"] == STRESS_DELTAS[ImpactLevel.MAJOR_SETBACK]
        # Negative valence + neuroticism = increase neuroticism
        assert deltas["trait_delta"] > 0
        assert deltas["trait_name"] == "neuroticism"
    
    def test_compute_deltas_major_boost(self):
        engine = PsychEngine()
        classification = EventClassification(
            impact_level=ImpactLevel.MAJOR_BOOST,
            valence=Valence.POSITIVE,
            primary_trait_affected=AffectedTrait.EXTRAVERSION,
            triggers_defense=False,
        )
        
        deltas = engine.compute_deltas(classification)
        
        # Major boost should decrease stress
        assert deltas["stress_delta"] < 0
        # Positive valence + extraversion = increase extraversion
        assert deltas["trait_delta"] > 0
        assert deltas["trait_name"] == "extraversion"
    
    def test_apply_event_updates_state(self):
        engine = PsychEngine()
        manager = create_manager_for_character("TestBot", neuroticism=0.4)
        psyche = manager.tree.psyche
        
        initial_stress = psyche.current.stress_meter
        initial_n = psyche.current.current_big_five.neuroticism
        
        classification = EventClassification(
            impact_level=ImpactLevel.MAJOR_SETBACK,
            valence=Valence.NEGATIVE,
            primary_trait_affected=AffectedTrait.NEUROTICISM,
        )
        
        new_state = engine.apply_event(psyche, classification)
        
        # Stress should have increased
        assert new_state.stress_meter > initial_stress
        # Neuroticism should have increased
        assert new_state.current_big_five.neuroticism > initial_n
    
    def test_apply_snap_back(self):
        engine = PsychEngine()
        manager = create_manager_for_character("TestBot", resilience=0.8)
        psyche = manager.tree.psyche
        
        # Manually set high stress
        psyche.current = psyche.current.model_copy(update={"stress_meter": 80.0})
        
        # Apply snap-back
        new_state = engine.apply_snap_back(psyche, time_units=1.0)
        
        # Stress should have decreased
        assert new_state.stress_meter < 80.0
    
    def test_deltas_are_deterministic(self):
        """Same classification should always produce same deltas."""
        engine = PsychEngine()
        classification = EventClassification(
            impact_level=ImpactLevel.MINOR_SETBACK,
            valence=Valence.NEGATIVE,
            primary_trait_affected=AffectedTrait.AGREEABLENESS,
        )
        
        deltas1 = engine.compute_deltas(classification)
        deltas2 = engine.compute_deltas(classification)
        
        assert deltas1 == deltas2


# =============================================================================
# MEM LISTENER TESTS
# =============================================================================

class TestMemListener:
    """Test MemListener event processing."""
    
    def test_process_event_adds_to_saga(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(manager, auto_classify=False)
        
        event = listener.process_event("Hello world!")
        
        assert len(manager.tree.saga) == 1
        assert event.content == "Hello world!"
    
    def test_process_event_with_classification(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(manager, auto_classify=True)
        
        initial_stress = manager.tree.psyche.current.stress_meter
        
        # MockLLM returns NEUTRAL by default, so stress shouldn't change much
        listener.process_event("Just a regular message")
        
        # With NEUTRAL classification, no stress change
        assert manager.tree.psyche.current.stress_meter == initial_stress
    
    def test_process_interaction(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(manager, auto_classify=False)
        
        user_event, agent_event = listener.process_interaction(
            "Hello bot!",
            "Hello human!"
        )
        
        assert len(manager.tree.saga) == 2
        assert "User:" in user_event.content
        assert "Agent:" in agent_event.content


class TestAccordionFolding:
    """Test the Accordion compression mechanism."""
    
    def test_fold_at_threshold(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(
            manager, 
            max_raw_nodes=5,  # Lower threshold for testing
            auto_classify=False,
        )
        
        # Add events up to threshold
        for i in range(6):
            listener.process_event(f"Event {i}")
        
        # Should have triggered folding
        raw_count = len(listener._get_raw_events())
        summary_count = len(listener._get_summaries())
        
        # NEW BEHAVIOR: Fold only HALF of events (3 out of 6), keep the other 3
        # So we should have 3 raw events + 1 summary
        assert raw_count == 3
        assert summary_count == 1
    
    def test_fold_only_half_of_events(self):
        """Test that only half of events are folded, not all."""
        manager = create_manager_for_character("TestBot")
        listener = MemListener(
            manager,
            max_raw_nodes=10,  # Higher threshold to test half behavior
            auto_classify=False,
        )
        
        # Add 12 events (exceeds 10 threshold)
        for i in range(12):
            listener.process_event(f"Event {i}")
        
        raw_count = len(listener._get_raw_events())
        summary_count = len(listener._get_summaries())
        
        # Should fold half (6) into summary, keep 6 raw
        assert raw_count == 6
        assert summary_count == 1
        
        # Verify the NEWER events are kept raw (Event 6-11)
        raw_events = listener._get_raw_events()
        for i, event in enumerate(raw_events):
            expected_idx = 6 + i
            assert f"Event {expected_idx}" in event.content
    
    def test_fold_preserves_chronological_order(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(
            manager,
            max_raw_nodes=4,  # Adjusted for half-folding
            auto_classify=False,
        )
        
        # Add 6 events (exceeds 4 threshold, will fold half = 3)
        for i in range(6):
            listener.process_event(f"Event {i}")
        
        saga = manager.tree.saga
        
        # First item should be a summary (folded from events 0-2)
        assert isinstance(saga[0], SummaryNode)
        # Remaining items should be raw (events 3-5)
        assert isinstance(saga[1], RawEventNode)
        assert "Event 3" in saga[1].content
    
    def test_atomic_fold_operation(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(
            manager,
            max_raw_nodes=6,
            auto_classify=False,
        )
        
        # Add 8 events (exceeds 6, will fold half = 4)
        for i in range(8):
            listener.process_event(f"Event {i}")
        
        # Should have 4 raw + 1 summary = 5 items
        assert len(manager.tree.saga) == 5
        
        # No events should be lost
        assert listener._fold_count == 1


class TestAccordionArchiving:
    """Test cold storage archival."""
    
    def test_archive_at_threshold(self):
        manager = create_manager_for_character("TestBot")
        cold_storage = MockColdStorage()
        listener = MemListener(
            manager,
            max_raw_nodes=2,
            max_summary_nodes=2,  # Lower threshold for testing
            cold_storage=cold_storage,
            auto_classify=False,
        )
        
        # Add enough events to create multiple summaries
        for i in range(10):
            listener.process_event(f"Event {i}")
        
        # Should have triggered archiving
        indices = listener._get_indices()
        
        # At least one summary should have been archived
        assert len(indices) >= 1
    
    def test_index_node_has_chapter_title(self):
        manager = create_manager_for_character("TestBot")
        cold_storage = MockColdStorage()
        listener = MemListener(
            manager,
            max_raw_nodes=2,
            max_summary_nodes=1,  # Very low for quick archival
            cold_storage=cold_storage,
            auto_classify=False,
        )
        
        # Add enough events to trigger archival
        for i in range(8):
            listener.process_event(f"Event {i}")
        
        indices = listener._get_indices()
        if indices:
            # Index should have a chapter title
            assert "Chapter" in indices[0].chapter_title
    
    def test_archived_content_in_cold_storage(self):
        manager = create_manager_for_character("TestBot")
        cold_storage = MockColdStorage()
        listener = MemListener(
            manager,
            max_raw_nodes=2,
            max_summary_nodes=1,
            cold_storage=cold_storage,
            auto_classify=False,
        )
        
        # Add enough events to trigger archival
        for i in range(8):
            listener.process_event(f"Event {i}")
        
        indices = listener._get_indices()
        if indices:
            # Should be able to retrieve from cold storage
            retrieved = cold_storage.retrieve(indices[0].vector_id)
            assert retrieved is not None


class TestRubberBandRecovery:
    """Test the rubber band snap-back via MemListener."""
    
    def test_tick_recovery_reduces_stress(self):
        manager = create_manager_for_character("TestBot", resilience=0.9)
        listener = MemListener(manager, auto_classify=False)
        
        # Manually set high stress
        manager.tree.psyche.current = manager.tree.psyche.current.model_copy(
            update={"stress_meter": 50.0}
        )
        
        # Apply recovery
        listener.tick_recovery(time_units=1.0)
        
        assert manager.tree.psyche.current.stress_meter < 50.0


class TestListenerStats:
    """Test listener statistics."""
    
    def test_get_stats(self):
        manager = create_manager_for_character("TestBot")
        listener = MemListener(
            manager,
            max_raw_nodes=3,
            auto_classify=False,
        )
        
        for i in range(5):
            listener.process_event(f"Event {i}")
        
        stats = listener.get_stats()
        
        assert "raw_events" in stats
        assert "summaries" in stats
        assert "total_folds" in stats
        assert stats["total_folds"] >= 1


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestStage2Integration:
    """End-to-end tests for Stage 2."""
    
    def test_full_accordion_cycle(self):
        """Test complete cycle: raw → summary → archive."""
        manager = create_manager_for_character("VTuberChan")
        cold_storage = MockColdStorage()
        listener = MemListener(
            manager,
            max_raw_nodes=3,
            max_summary_nodes=2,
            cold_storage=cold_storage,
            auto_classify=False,
        )
        
        # Simulate a stream session with many events
        for i in range(20):
            listener.process_event(f"Stream event {i}")
        
        # Should have all node types
        raw = listener._get_raw_events()
        summaries = listener._get_summaries()
        indices = listener._get_indices()
        
        # Should have some of each (exact numbers depend on thresholds)
        assert len(raw) > 0
        assert len(summaries) > 0 or len(indices) > 0  # Either summaries or archived
        
        # Context should still work
        context = listener.get_context()
        assert "VTuberChan" in context
    
    def test_psychological_update_through_listener(self):
        """Test that events update psychological state correctly."""
        manager = create_manager_for_character(
            "TestBot",
            neuroticism=0.4,
            resilience=0.5
        )
        listener = MemListener(manager, auto_classify=True)
        
        # Process several events (mock LLM returns NEUTRAL)
        for _ in range(5):
            listener.process_event("A normal message")
        
        # Apply recovery
        for _ in range(3):
            listener.tick_recovery()
        
        # State should be stable (no major drift with NEUTRAL events)
        drift = manager.tree.psyche.get_personality_drift()
        assert drift < 0.1  # Should be minimal drift


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
