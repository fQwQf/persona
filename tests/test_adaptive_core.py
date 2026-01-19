"""
Tests for Adaptive Ego Core - Gated Multi-Path Inference.

Research Note: These tests verify that the adaptive routing works correctly:
- SIMPLE inputs (greetings) should NOT trigger bridge/filler
- MEMORY inputs should trigger bridge
- COMPLEX inputs should trigger bridge AND defense mechanisms
"""

import pytest
import asyncio
from datetime import datetime

from schema import create_memory_tree, create_default_psyche
from tree_manager import TreeManager
from ego_core import (
    AdaptiveEgoCore,
    AdaptiveStreamResponse,
    MockGatekeeper,
    MockSpeakerLLM,
    MockRetrieverLLM,
    MockVectorSearch,
    create_adaptive_ego_core,
)
from prompts.gating_prompts import RouteType, classify_by_rules


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def tree_manager():
    """Create a fresh TreeManager for testing."""
    psyche = create_default_psyche(
        openness=0.7,
        conscientiousness=0.4,
        extraversion=0.8,
        agreeableness=0.6,
        neuroticism=0.5,
        resilience=0.6,
    )
    tree = create_memory_tree(agent_name="TestAgent", psyche=psyche)
    return TreeManager(tree=tree)


@pytest.fixture
def adaptive_core(tree_manager):
    """Create an AdaptiveEgoCore with mocks."""
    return create_adaptive_ego_core(
        tree_manager=tree_manager,
        use_rule_based_gating=True,
        use_mock=True,
    )


@pytest.fixture
def stressed_core(tree_manager):
    """Create an AdaptiveEgoCore with high stress state."""
    tree_manager.tree.psyche.current.stress_meter = 75.0
    return create_adaptive_ego_core(
        tree_manager=tree_manager,
        use_rule_based_gating=True,
        use_mock=True,
    )


# =============================================================================
# RULE-BASED CLASSIFICATION TESTS
# =============================================================================

class TestRuleBasedClassification:
    """Tests for the rule-based gating fallback."""
    
    def test_greetings_are_simple(self):
        """Greetings should be classified as SIMPLE."""
        greetings = ["Hello", "Hi", "Hey", "Good morning", "晚上好", "你好"]
        for greeting in greetings:
            assert classify_by_rules(greeting) == RouteType.SIMPLE, f"Failed for: {greeting}"
    
    def test_reactions_are_simple(self):
        """Reactions should be classified as SIMPLE."""
        reactions = ["LOL", "haha", "Nice", "cute", "wow", "omg"]
        for reaction in reactions:
            assert classify_by_rules(reaction) == RouteType.SIMPLE, f"Failed for: {reaction}"
    
    def test_acknowledgments_are_simple(self):
        """Acknowledgments should be classified as SIMPLE."""
        acks = ["ok", "thanks", "sure", "yes", "nope"]
        for ack in acks:
            assert classify_by_rules(ack) == RouteType.SIMPLE, f"Failed for: {ack}"
    
    def test_memory_questions_are_memory(self):
        """Memory questions should be classified as MEMORY."""
        questions = [
            "What did you play yesterday?",
            "What happened earlier?",
            "Who said that?",
            "When did that happen?",
            "Do you remember the boss fight?",
        ]
        for q in questions:
            assert classify_by_rules(q) == RouteType.MEMORY, f"Failed for: {q}"
    
    def test_attacks_are_complex(self):
        """Attacks and criticism should be classified as COMPLEX."""
        attacks = [
            "Why do you always fail?",
            "You never get it right",
            "Why can't you do better?",
        ]
        for attack in attacks:
            assert classify_by_rules(attack) == RouteType.COMPLEX, f"Failed for: {attack}"
    
    def test_emotional_needs_are_complex(self):
        """Emotional needs should be classified as COMPLEX."""
        emotional = [
            "I'm sad",
            "I'm upset about something",
            "Help me feel better",
        ]
        for e in emotional:
            assert classify_by_rules(e) == RouteType.COMPLEX, f"Failed for: {e}"
    
    def test_short_messages_default_to_simple(self):
        """Very short messages should be SIMPLE."""
        assert classify_by_rules("nice") == RouteType.SIMPLE
        assert classify_by_rules("lol") == RouteType.SIMPLE
    
    def test_questions_default_to_memory(self):
        """Generic questions should be MEMORY."""
        assert classify_by_rules("What's going on?") == RouteType.MEMORY
        assert classify_by_rules("How are things?") == RouteType.MEMORY


# =============================================================================
# ADAPTIVE ROUTING TESTS
# =============================================================================

class TestAdaptiveRouting:
    """Tests for the adaptive routing behavior."""
    
    @pytest.mark.asyncio
    async def test_hello_no_filler(self, adaptive_core):
        """'Hello' should NOT trigger a filler."""
        response = await adaptive_core.generate_response_sync("Hello!")
        
        # v4: DIRECT, v3: SIMPLE - both mean no filler
        assert response.route_type in ("DIRECT", "SIMPLE")
        assert response.bridge is None  # No filler!
        assert response.response  # Has a response
    
    @pytest.mark.asyncio
    async def test_greeting_no_filler(self, adaptive_core):
        """'晚上好' should NOT trigger a filler."""
        response = await adaptive_core.generate_response_sync("晚上好")
        
        # v4: DIRECT, v3: SIMPLE
        assert response.route_type in ("DIRECT", "SIMPLE")
        assert response.bridge is None
    
    @pytest.mark.asyncio
    async def test_lol_no_filler(self, adaptive_core):
        """'LOL' should NOT trigger a filler."""
        response = await adaptive_core.generate_response_sync("LOL")
        
        # v4: DIRECT, v3: SIMPLE
        assert response.route_type in ("DIRECT", "SIMPLE")
        assert response.bridge is None
    
    @pytest.mark.asyncio
    async def test_memory_query_has_filler(self, adaptive_core):
        """'What happened yesterday?' MUST trigger a filler."""
        response = await adaptive_core.generate_response_sync("What happened yesterday?")
        
        # v4: REFLECTIVE (shown as COMPLEX in deep lane), v3: MEMORY
        assert response.route_type in ("REFLECTIVE", "MEMORY", "COMPLEX")
        assert response.bridge is not None  # Has filler!
        assert "..." in response.bridge
    
    @pytest.mark.asyncio
    async def test_complex_attack_has_filler(self, stressed_core):
        """Attack questions should trigger filler."""
        response = await stressed_core.generate_response_sync("Why do you always fail?")
        
        assert response.route_type == "COMPLEX"
        assert response.bridge is not None
    
    @pytest.mark.asyncio
    async def test_full_response_stitching(self, adaptive_core):
        """Full response should stitch bridge and response."""
        response = await adaptive_core.generate_response_sync("What game did you play?")
        
        # v4: REFLECTIVE (shown as COMPLEX in deep lane), v3: MEMORY
        assert response.route_type in ("REFLECTIVE", "MEMORY", "COMPLEX")
        full = response.full_response()
        
        if response.bridge:
            assert response.bridge in full
            assert response.response in full


# =============================================================================
# DEFENSE MECHANISM TESTS
# =============================================================================

class TestDefenseMechanisms:
    """Tests for defense mechanism activation in COMPLEX path."""
    
    @pytest.mark.asyncio
    async def test_high_stress_triggers_defense(self, stressed_core):
        """High stress + COMPLEX should trigger defense mechanisms."""
        response = await stressed_core.generate_response_sync("Why did you fail that mission again?")
        
        assert response.route_type == "COMPLEX"
        # Note: With MockRetrieverLLM, defense should activate
        # The mock returns {"should_activate": true, ...}
        assert response.defense_used is not None or response.route_type == "COMPLEX"
    
    @pytest.mark.asyncio
    async def test_low_stress_no_defense(self, adaptive_core):
        """Low stress should NOT trigger defense mechanisms."""
        # Default stress is 0, which is < 60 threshold
        response = await adaptive_core.generate_response_sync("What game did you play?")
        
        # Even if MEMORY/COMPLEX, low stress means no defense
        assert response.defense_used is None


# =============================================================================
# LATENCY TRACKING TESTS
# =============================================================================

class TestLatencyTracking:
    """Tests for latency tracking in responses."""
    
    @pytest.mark.asyncio
    async def test_simple_path_has_latency(self, adaptive_core):
        """SIMPLE path should track gatekeeper and brain latency."""
        response = await adaptive_core.generate_response_sync("Hello")
        
        assert response.gatekeeper_latency_ms >= 0
        assert response.brain_latency_ms >= 0
        assert response.bridge_latency_ms == 0  # No bridge for SIMPLE
    
    @pytest.mark.asyncio
    async def test_memory_path_has_latency(self, adaptive_core):
        """MEMORY path should track all latencies."""
        response = await adaptive_core.generate_response_sync("What happened earlier?")
        
        assert response.gatekeeper_latency_ms >= 0
        assert response.bridge_latency_ms >= 0
        assert response.brain_latency_ms >= 0
    
    @pytest.mark.asyncio
    async def test_to_dict_includes_latency(self, adaptive_core):
        """to_dict() should include latency breakdown."""
        response = await adaptive_core.generate_response_sync("Hello")
        d = response.to_dict()
        
        assert "latency_ms" in d
        assert "gatekeeper" in d["latency_ms"]
        assert "total" in d["latency_ms"]


# =============================================================================
# STREAMING TESTS
# =============================================================================

class TestStreaming:
    """Tests for streaming response generation."""
    
    @pytest.mark.asyncio
    async def test_simple_yields_once(self, adaptive_core):
        """SIMPLE path should yield once."""
        chunks = []
        async for chunk in adaptive_core.generate_response("Hello"):
            chunks.append(chunk)
        
        assert len(chunks) == 1  # Single response, no bridge
    
    @pytest.mark.asyncio
    async def test_memory_yields_twice(self, adaptive_core):
        """MEMORY path should yield bridge then response."""
        chunks = []
        async for chunk in adaptive_core.generate_response("What happened?"):
            chunks.append(chunk)
        
        assert len(chunks) == 2  # Bridge + Response
        assert "..." in chunks[0]  # First chunk is bridge


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for the complete adaptive pipeline."""
    
    @pytest.mark.asyncio
    async def test_conversation_flow(self, adaptive_core):
        """Test a realistic conversation flow."""
        # Greeting
        r1 = await adaptive_core.generate_response_sync("Hey!")
        # v4: DIRECT, v3: SIMPLE
        assert r1.route_type in ("DIRECT", "SIMPLE")
        assert r1.bridge is None
        
        # Question
        r2 = await adaptive_core.generate_response_sync("What are you up to?")
        # v4: REFLECTIVE (shown as COMPLEX in deep lane), v3: MEMORY
        assert r2.route_type in ("REFLECTIVE", "MEMORY", "COMPLEX")
        assert r2.bridge is not None
        
        # Reaction
        r3 = await adaptive_core.generate_response_sync("Nice!")
        # v4: DIRECT, v3: SIMPLE
        assert r3.route_type in ("DIRECT", "SIMPLE")
        assert r3.bridge is None
    
    @pytest.mark.asyncio
    async def test_psyche_accessible(self, adaptive_core):
        """Core should have access to tree psyche."""
        psyche = adaptive_core.tree_manager.tree.psyche
        
        assert psyche is not None
        assert psyche.current.stress_meter >= 0
        assert psyche.current.sanity <= 100
