"""
Tests for EgoCore Dual-Stream Inference (Stage 3).

Validates:
1. Parallel execution of System 1 and System 2
2. System 1 latency target (<500ms)
3. Defense-triggered HyDE retrieval
4. Response stitching
"""

import pytest
import asyncio
import time

from schema import create_memory_tree
from tree_manager import TreeManager, create_manager_for_character
from ego_core import (
    EgoCore,
    DualStreamResponse,
    MockAsyncLLM,
    MockVectorSearch,
    create_ego_core,
)
from prompts.inference_prompts import (
    get_mood_from_state,
    get_fallback_filler,
    format_reflex_prompt,
    FALLBACK_FILLERS,
)


# =============================================================================
# PROMPT TESTS
# =============================================================================

class TestInferencePrompts:
    """Test inference prompt utilities."""
    
    def test_get_mood_stressed(self):
        mood = get_mood_from_state(stress=85.0, sanity=50.0, neuroticism=0.5)
        assert mood == "stressed"
    
    def test_get_mood_happy(self):
        mood = get_mood_from_state(stress=10.0, sanity=90.0, neuroticism=0.5)
        assert mood == "happy"
    
    def test_get_mood_anxious(self):
        mood = get_mood_from_state(stress=65.0, sanity=80.0, neuroticism=0.7)
        assert mood == "anxious"
    
    def test_get_fallback_filler(self):
        filler = get_fallback_filler("stressed")
        assert filler in FALLBACK_FILLERS["stressed"]
    
    def test_format_reflex_prompt(self):
        prompt = format_reflex_prompt(
            agent_name="TestBot",
            mood="happy",
            stress=20.0,
            message="Hello!",
        )
        assert "TestBot" in prompt
        assert "happy" in prompt
        assert "Hello!" in prompt


# =============================================================================
# MOCK LLM TESTS
# =============================================================================

class TestMockAsyncLLM:
    """Test mock LLM behavior."""
    
    @pytest.mark.asyncio
    async def test_generate_fast(self):
        llm = MockAsyncLLM(system1_delay=0.05)
        result = await llm.generate_fast("test prompt")
        assert result == "Hmm..."
    
    @pytest.mark.asyncio
    async def test_generate(self):
        llm = MockAsyncLLM(system2_delay=0.1)
        result = await llm.generate("test prompt")
        assert len(result) > 0


# =============================================================================
# DUAL STREAM RESPONSE TESTS
# =============================================================================

class TestDualStreamResponse:
    """Test response dataclass."""
    
    def test_stitched_response(self):
        response = DualStreamResponse(
            reflex="Wait, what?",
            reflection="That's a great point, let me explain...",
        )
        stitched = response.stitched_response()
        assert "Wait, what?" in stitched
        assert "That's a great point" in stitched
    
    def test_to_dict(self):
        response = DualStreamResponse(
            reflex="Hmm...",
            reflection="I see what you mean.",
            defense_used="RATIONALIZATION",
        )
        d = response.to_dict()
        assert d["reflex"] == "Hmm..."
        assert d["defense_used"] == "RATIONALIZATION"
        assert "full_response" in d


# =============================================================================
# EGO CORE TESTS
# =============================================================================

class TestEgoCore:
    """Test EgoCore functionality."""
    
    @pytest.mark.asyncio
    async def test_generate_response_yields_two_parts(self):
        """Response should yield reflex first, then reflection."""
        manager = create_manager_for_character("TestBot")
        core = EgoCore(manager)
        
        parts = []
        async for part in core.generate_response("Hello!"):
            parts.append(part)
        
        assert len(parts) == 2
        # First part is reflex (short)
        assert len(parts[0]) < 50
        # Second part is reflection (longer)
        assert len(parts[1]) > 5
    
    @pytest.mark.asyncio
    async def test_generate_response_sync(self):
        """Test synchronous wrapper."""
        manager = create_manager_for_character("TestBot")
        core = EgoCore(manager)
        
        response = await core.generate_response_sync("What's up?")
        
        assert isinstance(response, DualStreamResponse)
        assert response.reflex is not None
        assert response.reflection is not None
    
    @pytest.mark.asyncio
    async def test_system1_under_500ms(self):
        """System 1 should complete in under 500ms."""
        manager = create_manager_for_character("TestBot")
        # Use very fast mock
        llm = MockAsyncLLM(system1_delay=0.01, system2_delay=0.5)
        core = EgoCore(manager, llm=llm)
        
        start = time.perf_counter()
        
        async for part in core.generate_response("Test"):
            # Measure time to first yield
            elapsed_ms = (time.perf_counter() - start) * 1000
            break  # Only measure first part
        
        assert elapsed_ms < 500, f"System 1 took {elapsed_ms}ms, expected <500ms"
    
    @pytest.mark.asyncio
    async def test_parallel_execution(self):
        """System 1 and 2 should run in parallel."""
        manager = create_manager_for_character("TestBot")
        # System 1 = 100ms, System 2 = 500ms
        llm = MockAsyncLLM(system1_delay=0.1, system2_delay=0.5)
        core = EgoCore(manager, llm=llm)
        
        start = time.perf_counter()
        response = await core.generate_response_sync("Test")
        total_time = (time.perf_counter() - start) * 1000
        
        # If sequential, would be 600ms+
        # If parallel, should be ~500ms (the slower of the two)
        assert total_time < 650, f"Took {total_time}ms, appears sequential"


class TestDefenseActivation:
    """Test defense mechanism triggering."""
    
    @pytest.mark.asyncio
    async def test_high_stress_triggers_defense(self):
        """High stress should trigger defense mechanism check."""
        manager = create_manager_for_character("TestBot")
        # Set high stress
        manager.tree.psyche.current = manager.tree.psyche.current.model_copy(
            update={"stress_meter": 80.0}
        )
        
        core = EgoCore(manager, defense_stress_threshold=60.0)
        response = await core.generate_response_sync("Why did you fail?")
        
        # Mock LLM returns RATIONALIZATION when asked about defense
        assert response.defense_used is not None
    
    @pytest.mark.asyncio
    async def test_low_stress_no_defense(self):
        """Low stress should not trigger defense."""
        manager = create_manager_for_character("TestBot")
        # Keep stress low (default is 0)
        
        core = EgoCore(manager, defense_stress_threshold=60.0)
        response = await core.generate_response_sync("How are you?")
        
        # No defense should be triggered
        assert response.defense_used is None


class TestHyDERetrieval:
    """Test Intent-Driven HyDE retrieval."""
    
    @pytest.mark.asyncio
    async def test_hyde_generates_hypothetical_memories(self):
        """HyDE should generate and search for hypothetical memories."""
        manager = create_manager_for_character("TestBot")
        # High stress to trigger defense
        manager.tree.psyche.current = manager.tree.psyche.current.model_copy(
            update={"stress_meter": 90.0}
        )
        
        core = EgoCore(manager, enable_hyde=True)
        response = await core.generate_response_sync("You messed up!")
        
        # Should have retrieved memories via HyDE
        assert len(response.retrieved_memories) > 0
    
    @pytest.mark.asyncio
    async def test_hyde_disabled(self):
        """When HyDE is disabled, no retrieval should happen."""
        manager = create_manager_for_character("TestBot")
        manager.tree.psyche.current = manager.tree.psyche.current.model_copy(
            update={"stress_meter": 90.0}
        )
        
        core = EgoCore(manager, enable_hyde=False)
        response = await core.generate_response_sync("You messed up!")
        
        # No memories retrieved when HyDE disabled
        assert len(response.retrieved_memories) == 0


class TestPerformanceStats:
    """Test performance tracking."""
    
    @pytest.mark.asyncio
    async def test_get_performance_stats(self):
        manager = create_manager_for_character("TestBot")
        core = EgoCore(manager)
        
        await core.generate_response_sync("Hello")
        
        stats = core.get_performance_stats()
        
        assert "system1_latency_ms" in stats
        assert "system2_latency_ms" in stats
        assert "system1_under_500ms" in stats


class TestResponseStitching:
    """Test that responses are properly stitched."""
    
    @pytest.mark.asyncio
    async def test_stitched_response_format(self):
        manager = create_manager_for_character("VTuberChan")
        core = EgoCore(manager)
        
        response = await core.generate_response_sync("Tell me a joke")
        
        # Stitched response should contain both parts
        full = response.stitched_response()
        assert response.reflex in full
        assert response.reflection in full


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestStage3Integration:
    """End-to-end integration tests."""
    
    @pytest.mark.asyncio
    async def test_full_conversation_flow(self):
        """Test a complete conversation turn."""
        manager = create_manager_for_character(
            name="VTuberChan",
            neuroticism=0.6,
            extraversion=0.8,
        )
        
        core = create_ego_core(manager, use_ollama=False)
        
        # Simulate a conversation turn
        response = await core.generate_response_sync(
            "Hey VTuberChan, how's the stream going?"
        )
        
        # Should have valid response
        assert response.reflex
        assert response.reflection
        
        # Latencies should be recorded
        assert response.system1_latency_ms > 0
        assert response.system2_latency_ms > 0
    
    @pytest.mark.asyncio
    async def test_stressful_conversation_with_defense(self):
        """Test conversation under stress with defense activation."""
        manager = create_manager_for_character(
            name="VTuberChan",
            neuroticism=0.7,
        )
        
        # Simulate building stress
        manager.tree.psyche.current = manager.tree.psyche.current.model_copy(
            update={"stress_meter": 85.0}
        )
        
        core = EgoCore(
            manager,
            defense_stress_threshold=70.0,
            enable_hyde=True,
        )
        
        response = await core.generate_response_sync(
            "Wow you really suck at this game!"
        )
        
        # Defense should have been triggered
        assert response.defense_used is not None
        
        # Should have retrieved supporting memories
        assert len(response.retrieved_memories) > 0
        
        # Full response should be coherent
        full = response.stitched_response()
        assert len(full) > 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
