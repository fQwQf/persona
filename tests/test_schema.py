"""
Tests for Ego-Tree Schema and TreeManager.

Validates:
1. Rubber Band psychology dynamics
2. Accordion memory compression
3. LLM context serialization
"""

import pytest
from datetime import datetime, timedelta

from schema import (
    BigFiveTraits,
    BasePersonality,
    CurrentState,
    DefenseRegistry,
    DefenseMechanism,
    DefenseThreshold,
    PsycheNode,
    RawEventNode,
    SummaryNode,
    EmotionalValence,
    Agenda,
    MemoryTree,
    create_default_psyche,
    create_memory_tree,
)

from tree_manager import TreeManager, create_manager_for_character


# =============================================================================
# SCHEMA TESTS
# =============================================================================

class TestBigFiveTraits:
    """Test BigFiveTraits model."""
    
    def test_default_values(self):
        traits = BigFiveTraits()
        assert traits.openness == 0.5
        assert traits.conscientiousness == 0.5
        assert traits.extraversion == 0.5
        assert traits.agreeableness == 0.5
        assert traits.neuroticism == 0.5
    
    def test_to_dict(self):
        traits = BigFiveTraits(openness=0.8, neuroticism=0.3)
        d = traits.to_dict()
        assert d["O"] == 0.8
        assert d["N"] == 0.3
    
    def test_distance_from(self):
        traits1 = BigFiveTraits(openness=0.0, conscientiousness=0.0, 
                                 extraversion=0.0, agreeableness=0.0, neuroticism=0.0)
        traits2 = BigFiveTraits(openness=1.0, conscientiousness=1.0,
                                 extraversion=1.0, agreeableness=1.0, neuroticism=1.0)
        # Distance should be sqrt(5) ≈ 2.236
        distance = traits1.distance_from(traits2)
        assert 2.2 < distance < 2.3
    
    def test_clamping(self):
        """Values should be clamped to 0.0-1.0."""
        with pytest.raises(ValueError):
            BigFiveTraits(openness=1.5)
        with pytest.raises(ValueError):
            BigFiveTraits(neuroticism=-0.1)


class TestBasePersonality:
    """Test BasePersonality (Anchor) immutability."""
    
    def test_immutability(self):
        """BasePersonality should be immutable after creation."""
        base = BasePersonality(
            base_big_five=BigFiveTraits(openness=0.7),
            resilience=0.8
        )
        # Pydantic frozen model should prevent attribute changes
        with pytest.raises(Exception):  # ValidationError for frozen model
            base.resilience = 0.5


class TestCurrentState:
    """Test CurrentState (Elastic) behavior."""
    
    def test_fluctuation(self):
        """CurrentState should allow modifications."""
        state = CurrentState(stress_meter=50.0, sanity=80.0)
        # Create new instance with updated values (Pydantic way)
        new_state = state.model_copy(update={"stress_meter": 75.0})
        assert new_state.stress_meter == 75.0
        assert new_state.sanity == 80.0
    
    def test_is_stressed(self):
        state = CurrentState(stress_meter=60.0)
        assert state.is_stressed(threshold=50.0) is True
        assert state.is_stressed(threshold=70.0) is False
    
    def test_is_unstable(self):
        state = CurrentState(sanity=25.0)
        assert state.is_unstable(threshold=30.0) is True
        assert state.is_unstable(threshold=20.0) is False


class TestDefenseRegistry:
    """Test defense mechanism activation."""
    
    def test_threshold_activation(self):
        registry = DefenseRegistry()
        registry.add_mechanism(DefenseMechanism.PROJECTION, stress_threshold=60.0)
        registry.add_mechanism(DefenseMechanism.DENIAL, stress_threshold=80.0)
        
        # At stress 70, only Projection should trigger
        active = registry.get_active_mechanisms(stress=70.0, sanity=100.0)
        assert DefenseMechanism.PROJECTION in active
        assert DefenseMechanism.DENIAL not in active
        
        # At stress 85, both should trigger
        active = registry.get_active_mechanisms(stress=85.0, sanity=100.0)
        assert DefenseMechanism.PROJECTION in active
        assert DefenseMechanism.DENIAL in active
    
    def test_sanity_threshold(self):
        registry = DefenseRegistry()
        registry.add_mechanism(
            DefenseMechanism.REGRESSION, 
            stress_threshold=100.0,  # Never triggers on stress alone
            sanity_threshold=30.0    # But triggers on low sanity
        )
        
        # Low sanity should trigger
        active = registry.get_active_mechanisms(stress=10.0, sanity=25.0)
        assert DefenseMechanism.REGRESSION in active


class TestPsycheNode:
    """Test unified PsycheNode behavior."""
    
    def test_personality_drift(self):
        psyche = create_default_psyche(
            openness=0.5, conscientiousness=0.5, extraversion=0.5,
            agreeableness=0.5, neuroticism=0.5
        )
        
        # Initially, no drift (current matches base)
        assert psyche.get_personality_drift() < 0.01
        
        # Modify current state
        psyche.current.current_big_five = BigFiveTraits(
            openness=0.8, conscientiousness=0.5, extraversion=0.5,
            agreeableness=0.5, neuroticism=0.5
        )
        
        # Now drift should be 0.3 (openness changed by 0.3)
        drift = psyche.get_personality_drift()
        assert 0.29 < drift < 0.31


class TestMemoryNodes:
    """Test RawEventNode and SummaryNode."""
    
    def test_raw_event_creation(self):
        event = RawEventNode(
            id="evt-001",
            content="User said hello",
            emotional_valence=EmotionalValence.POSITIVE,
            importance_score=0.7
        )
        assert event.content == "User said hello"
        assert event.emotional_valence == EmotionalValence.POSITIVE
    
    def test_raw_event_prompt_line(self):
        event = RawEventNode(
            id="evt-001",
            content="User said hello",
            emotional_valence=EmotionalValence.POSITIVE,
        )
        line = event.to_prompt_line()
        assert "User said hello" in line
        assert "🙂" in line  # Positive emoji
    
    def test_summary_node_creation(self):
        summary = SummaryNode(
            id="sum-001",
            time_range_start=datetime.now() - timedelta(hours=2),
            time_range_end=datetime.now() - timedelta(hours=1),
            summary_text="Had a productive conversation about AI",
            event_count=5,
            vector_id=None  # Not yet archived
        )
        assert summary.event_count == 5
        assert summary.vector_id is None
    
    def test_summary_prompt_line(self):
        summary = SummaryNode(
            id="sum-001",
            time_range_start=datetime.now() - timedelta(hours=2),
            time_range_end=datetime.now() - timedelta(hours=1),
            summary_text="Had a productive conversation",
            event_count=5,
        )
        line = summary.to_prompt_line()
        assert "5 events" in line
        assert "productive conversation" in line


class TestMemoryTree:
    """Test the complete MemoryTree structure."""
    
    def test_mixed_saga_nodes(self):
        """Saga should accept both Raw and Summary nodes."""
        tree = create_memory_tree(agent_name="TestAgent")
        
        # Add a raw event
        raw = RawEventNode(id="evt-1", content="Hello")
        tree.saga.append(raw)
        
        # Add a summary
        summary = SummaryNode(
            id="sum-1",
            time_range_start=datetime.now(),
            time_range_end=datetime.now(),
            summary_text="Earlier events",
            event_count=3,
        )
        tree.saga.append(summary)
        
        assert len(tree.saga) == 2
        assert isinstance(tree.saga[0], RawEventNode)
        assert isinstance(tree.saga[1], SummaryNode)
    
    def test_get_recent_events(self):
        tree = create_memory_tree(agent_name="TestAgent")
        
        for i in range(15):
            tree.saga.append(RawEventNode(id=f"evt-{i}", content=f"Event {i}"))
        
        recent = tree.get_recent_events(count=5)
        assert len(recent) == 5
        assert recent[-1].content == "Event 14"  # Most recent
    
    def test_to_prompt_context_structure(self):
        """Verify context prioritizes CurrentState over Base."""
        tree = create_memory_tree(agent_name="TestAgent")
        tree.psyche.current = CurrentState(
            stress_meter=75.0,
            sanity=60.0,
        )
        
        context = tree.to_prompt_context()
        
        # CurrentState should appear first
        stress_pos = context.find("Stress:")
        base_pos = context.find("Core Identity")
        
        assert stress_pos < base_pos, "CurrentState should appear before Base"
        assert "75/100" in context  # Stress level
        assert "TestAgent" in context  # Agent name


# =============================================================================
# TREE MANAGER TESTS
# =============================================================================

class TestTreeManager:
    """Test TreeManager operations."""
    
    def test_add_event(self):
        manager = create_manager_for_character("TestBot")
        event = manager.add_event(
            content="User greeted the bot",
            emotional_valence=EmotionalValence.POSITIVE,
        )
        
        assert len(manager.tree.saga) == 1
        assert event.content == "User greeted the bot"
    
    def test_apply_stress(self):
        manager = create_manager_for_character("TestBot")
        initial_stress = manager.tree.psyche.current.stress_meter
        
        manager.apply_stress(stress_delta=30.0)
        
        assert manager.tree.psyche.current.stress_meter == initial_stress + 30.0
    
    def test_stress_clamping(self):
        manager = create_manager_for_character("TestBot")
        
        # Apply excessive stress
        manager.apply_stress(stress_delta=150.0)
        
        # Should clamp to 100
        assert manager.tree.psyche.current.stress_meter == 100.0
    
    def test_tick_recovery(self):
        manager = create_manager_for_character("TestBot", resilience=0.8)
        
        # Apply stress
        manager.apply_stress(stress_delta=50.0)
        assert manager.tree.psyche.current.stress_meter == 50.0
        
        # Tick recovery
        manager.tick_recovery(time_units=1.0)
        
        # Stress should have decreased
        assert manager.tree.psyche.current.stress_meter < 50.0
    
    def test_saga_compression(self):
        manager = TreeManager(compression_threshold=10, compression_ratio=5)
        
        # Add many events
        for i in range(12):
            manager.add_event(content=f"Event {i}")
        
        # Compression should have occurred
        summaries = manager.tree.get_summaries()
        assert len(summaries) >= 1
    
    def test_get_context(self):
        manager = create_manager_for_character("TestBot")
        manager.add_event("Said hello")
        manager.apply_stress(stress_delta=40.0)
        
        context = manager.get_context()
        
        assert "Said hello" in context
        assert "40/100" in context  # Stress
    
    def test_agenda_management(self):
        manager = create_manager_for_character("TestBot")
        
        manager.set_goal("Entertain the audience")
        manager.add_task("Tell a joke")
        manager.add_task("Sing a song")
        
        assert manager.tree.agenda.current_goal == "Entertain the audience"
        assert len(manager.tree.agenda.task_queue) == 2
        
        task = manager.complete_task()
        assert task == "Tell a joke"
        assert len(manager.tree.agenda.task_queue) == 1


class TestRubberBandDynamics:
    """Test the rubber band psychology model."""
    
    def test_personality_perturbation(self):
        manager = create_manager_for_character(
            "TestBot", 
            neuroticism=0.5,
            resilience=0.5
        )
        
        initial_n = manager.tree.psyche.current.current_big_five.neuroticism
        
        # Apply stress with personality perturbation
        manager.apply_stress(
            stress_delta=20.0,
            personality_perturbation={"neuroticism": 0.2}
        )
        
        new_n = manager.tree.psyche.current.current_big_five.neuroticism
        assert new_n == initial_n + 0.2
    
    def test_recovery_toward_base(self):
        manager = create_manager_for_character(
            "TestBot",
            neuroticism=0.3,
            resilience=1.0  # High resilience for fast recovery
        )
        
        # Perturb neuroticism upward
        manager.apply_stress(
            stress_delta=10.0,
            personality_perturbation={"neuroticism": 0.3}
        )
        
        perturbed_n = manager.tree.psyche.current.current_big_five.neuroticism
        assert perturbed_n > 0.3  # Drifted up
        
        # Multiple recovery ticks
        for _ in range(10):
            manager.tick_recovery(time_units=1.0)
        
        recovered_n = manager.tree.psyche.current.current_big_five.neuroticism
        
        # Should have moved back toward base (0.3)
        assert recovered_n < perturbed_n


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """End-to-end integration tests."""
    
    def test_full_session_flow(self):
        """Simulate a streaming session with events, stress, and recovery."""
        manager = create_manager_for_character(
            name="VTuberChan",
            openness=0.7,
            extraversion=0.8,
            neuroticism=0.4,
            resilience=0.6
        )
        
        manager.set_goal("Entertain viewers for 2 hours")
        
        # Warm greeting from chat
        manager.add_event(
            "Chat is very welcoming today!",
            emotional_valence=EmotionalValence.VERY_POSITIVE
        )
        
        # A troll appears
        manager.add_event(
            "Troll says something mean",
            emotional_valence=EmotionalValence.NEGATIVE
        )
        manager.apply_stress(stress_delta=25.0)
        
        # Check state
        snapshot = manager.get_state_snapshot()
        assert snapshot["stress"] == 25.0
        
        # Recovery period
        for _ in range(5):
            manager.tick_recovery()
        
        # Stress should have decreased
        new_snapshot = manager.get_state_snapshot()
        assert new_snapshot["stress"] < 25.0
        
        # Get context for LLM
        context = manager.get_context()
        assert "VTuberChan" in context
        assert "troll" in context.lower() or "mean" in context.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
