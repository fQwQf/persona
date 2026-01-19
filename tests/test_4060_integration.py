"""
RTX 4060 Integration Tests: End-to-end testing on 8GB VRAM.

Research Note: This test suite validates the entire system on consumer-grade
hardware. The key constraints are:
1. VRAM budget: ~6.1 GB (Reflex 0.6B + Retriever 4B + Speaker 4B)
2. Latency targets: Bridge <500ms, Fast Lane <1s, Deep Lane <3s
3. Quality baseline: Must maintain personality consistency

Run with:
    pytest tests/test_4060_integration.py -v --config config_4060.json
"""

import pytest
import asyncio
import time
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from schema import MemoryTree, EmotionalValence, create_memory_tree, create_default_psyche
from tree_manager import TreeManager
from mem_listener import MemListener
from ego_core import AdaptiveEgoCore, CognitiveRouter
from model_config import DualModelConfig


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def config_4060():
    """Load RTX 4060 optimized configuration."""
    config_path = Path(__file__).parent.parent / "config_4060.json"
    if not config_path.exists():
        pytest.skip(f"Config not found: {config_path}")
    
    config = DualModelConfig.from_json(str(config_path))
    print("\n=== RTX 4060 Configuration ===")
    print(f"Reflex: {config.reflex_model.model_name}")
    print(f"Retriever: {config.retriever_model.model_name}")
    print(f"Speaker: {config.speaker_model.model_name}")
    return config


@pytest.fixture
def tree_manager():
    """Create a tree manager with test character."""
    psyche = create_default_psyche(
        openness=0.7,
        conscientiousness=0.4,
        extraversion=0.8,
        agreeableness=0.6,
        neuroticism=0.5,
    )
    tree = create_memory_tree("TestVTuber", psyche)
    return TreeManager(tree)


@pytest.fixture
async def ego_core(tree_manager, config_4060):
    """Create EgoCore with 4060 config (use mock for CI)."""
    # Use mock in CI/testing, real models locally
    USE_REAL_MODELS = False  # Set to True for actual 4060 testing
    
    if USE_REAL_MODELS:
        from ego_core import create_ego_core_from_config
        core = create_ego_core_from_config(tree_manager, config_4060)
    else:
        # Mock for fast testing
        from ego_core import MockAsyncLLM, MockVectorSearch
        router = CognitiveRouter(use_rules=True)
        core = AdaptiveEgoCore(
            tree_manager=tree_manager,
            router=router,
            speaker_llm=MockAsyncLLM(),
            retriever_llm=MockAsyncLLM(),
            vector_search=MockVectorSearch(),
        )
    
    yield core


@pytest.fixture
def mem_listener(tree_manager):
    """Create memory listener."""
    return MemListener(tree_manager, max_raw_nodes=10, max_summary_nodes=5)


# =============================================================================
# TEST SUITE 1: BASIC FUNCTIONALITY
# =============================================================================

class TestBasicFunctionality:
    """Test core functionality on 4060."""
    
    @pytest.mark.asyncio
    async def test_simple_greeting(self, ego_core):
        """Test fast lane with simple greeting."""
        response = await ego_core.generate_response_sync("Hi!")
        
        assert response is not None
        assert len(response.response) > 0
        assert response.route_type in ["DIRECT", "SIMPLE"]
        print(f"\n✓ Greeting response: {response.full_response()}")
    
    @pytest.mark.asyncio
    async def test_memory_query(self, ego_core):
        """Test deep lane with memory query."""
        response = await ego_core.generate_response_sync("What did you play yesterday?")
        
        assert response is not None
        assert response.route_type in ["REFLECTIVE", "MEMORY"]
        assert response.bridge is not None  # Should have bridge filler
        print(f"\n✓ Memory query:")
        print(f"  Bridge: {response.bridge}")
        print(f"  Response: {response.response}")
    
    @pytest.mark.asyncio
    async def test_emotional_trigger(self, ego_core):
        """Test defense mechanism activation."""
        # Apply stress first
        ego_core.tree_manager.apply_stress(stress_delta=70, sanity_delta=-30)
        
        response = await ego_core.generate_response_sync("Why do you always fail?")
        
        assert response is not None
        print(f"\n✓ Emotional response (stress={ego_core.tree_manager.tree.psyche.current.stress_meter}):")
        print(f"  Defense: {response.defense_used}")
        print(f"  Response: {response.full_response()}")


# =============================================================================
# TEST SUITE 2: PERFORMANCE BENCHMARKS
# =============================================================================

class TestPerformance:
    """Performance benchmarks for RTX 4060."""
    
    @pytest.mark.asyncio
    async def test_bridge_latency(self, ego_core):
        """Verify Bridge filler is <500ms."""
        start = time.perf_counter()
        response = await ego_core.generate_response_sync("What happened earlier?")
        bridge_latency = response.bridge_latency_ms
        
        print(f"\n✓ Bridge latency: {bridge_latency:.2f}ms")
        assert bridge_latency < 500, f"Bridge too slow: {bridge_latency}ms"
    
    @pytest.mark.asyncio
    async def test_fast_lane_latency(self, ego_core):
        """Verify Fast Lane is <1s."""
        start = time.perf_counter()
        response = await ego_core.generate_response_sync("LOL")
        total_latency = (time.perf_counter() - start) * 1000
        
        print(f"\n✓ Fast Lane latency: {total_latency:.2f}ms")
        assert total_latency < 1000, f"Fast lane too slow: {total_latency}ms"
    
    @pytest.mark.asyncio
    async def test_deep_lane_latency(self, ego_core):
        """Verify Deep Lane is <3s (relaxed for 4B models)."""
        start = time.perf_counter()
        response = await ego_core.generate_response_sync("Tell me about your experience with this game.")
        total_latency = (time.perf_counter() - start) * 1000
        
        print(f"\n✓ Deep Lane latency: {total_latency:.2f}ms")
        assert total_latency < 3000, f"Deep lane too slow: {total_latency}ms"
    
    @pytest.mark.asyncio
    async def test_throughput(self, ego_core):
        """Test multiple requests in sequence."""
        messages = ["Hi", "How are you?", "What's your favorite game?"]
        
        start = time.perf_counter()
        responses = []
        for msg in messages:
            resp = await ego_core.generate_response_sync(msg)
            responses.append(resp)
        
        total_time = time.perf_counter() - start
        avg_time = total_time / len(messages)
        
        print(f"\n✓ Throughput test:")
        print(f"  Total: {total_time:.2f}s for {len(messages)} messages")
        print(f"  Average: {avg_time:.2f}s per message")
        
        assert all(r is not None for r in responses)


# =============================================================================
# TEST SUITE 3: COGNITIVE ROUTING
# =============================================================================

class TestCognitiveRouting:
    """Test routing logic accuracy."""
    
    @pytest.mark.asyncio
    async def test_greeting_routes_to_direct(self, ego_core):
        """Greetings should use Fast Lane."""
        test_cases = ["Hi", "Hello", "Good morning", "Hey there", "晚上好"]
        
        for msg in test_cases:
            response = await ego_core.generate_response_sync(msg)
            assert response.route_type in ["DIRECT", "SIMPLE"], \
                f"'{msg}' should route DIRECT, got {response.route_type}"
        
        print(f"\n✓ All {len(test_cases)} greetings routed to DIRECT")
    
    @pytest.mark.asyncio
    async def test_memory_routes_to_reflective(self, ego_core):
        """Memory queries should use Deep Lane."""
        test_cases = [
            "What did you do yesterday?",
            "Remember that time?",
            "你刚才说什么？",
            "When was the last stream?",
        ]
        
        for msg in test_cases:
            response = await ego_core.generate_response_sync(msg)
            assert response.route_type in ["REFLECTIVE", "MEMORY"], \
                f"'{msg}' should route REFLECTIVE, got {response.route_type}"
        
        print(f"\n✓ All {len(test_cases)} memory queries routed to REFLECTIVE")
    
    @pytest.mark.asyncio
    async def test_attack_routes_to_reflective(self, ego_core):
        """Attacks/criticism should use Deep Lane."""
        test_cases = [
            "Why do you always fail?",
            "You suck at this game",
            "为什么总是输？",
        ]
        
        for msg in test_cases:
            response = await ego_core.generate_response_sync(msg)
            assert response.route_type in ["REFLECTIVE", "COMPLEX"], \
                f"'{msg}' should route REFLECTIVE, got {response.route_type}"
        
        print(f"\n✓ All {len(test_cases)} attacks routed to REFLECTIVE")


# =============================================================================
# TEST SUITE 4: PERSONALITY CONSISTENCY
# =============================================================================

class TestPersonalityConsistency:
    """Test that personality state affects responses."""
    
    @pytest.mark.asyncio
    async def test_calm_vs_angry_response(self, ego_core):
        """Same input should differ based on psychological state."""
        test_input = "Hi"
        
        # Test 1: Calm state
        ego_core.tree_manager.tree.psyche.current.stress_meter = 10
        ego_core.tree_manager.tree.psyche.current.sanity = 90
        response_calm = await ego_core.generate_response_sync(test_input)
        
        # Test 2: Angry state
        ego_core.tree_manager.tree.psyche.current.stress_meter = 95
        ego_core.tree_manager.tree.psyche.current.sanity = 30
        response_angry = await ego_core.generate_response_sync(test_input)
        
        print(f"\n✓ Personality consistency:")
        print(f"  Calm (stress=10): {response_calm.response}")
        print(f"  Angry (stress=95): {response_angry.response}")
        
        # Responses should be different (rough heuristic)
        assert response_calm.response != response_angry.response, \
            "Calm and angry responses should differ"
    
    @pytest.mark.asyncio
    async def test_personality_drift_recovery(self, tree_manager):
        """Test rubber band snap-back."""
        psyche = tree_manager.tree.psyche
        base_stress = psyche.base.base_big_five.neuroticism
        
        # Apply stress
        tree_manager.apply_stress(stress_delta=50)
        stressed_neuroticism = psyche.current.current_big_five.neuroticism
        
        # Apply recovery
        for _ in range(5):
            tree_manager.tick_recovery(time_units=1.0)
        
        recovered_neuroticism = psyche.current.current_big_five.neuroticism
        
        print(f"\n✓ Rubber band recovery:")
        print(f"  Base: {base_stress:.2f}")
        print(f"  After stress: {stressed_neuroticism:.2f}")
        print(f"  After recovery: {recovered_neuroticism:.2f}")
        
        # Should move toward base
        assert abs(recovered_neuroticism - base_stress) < abs(stressed_neuroticism - base_stress), \
            "Recovery should reduce drift"


# =============================================================================
# TEST SUITE 5: MEMORY MANAGEMENT
# =============================================================================

class TestMemoryManagement:
    """Test Accordion compression on 4060."""
    
    def test_event_addition(self, mem_listener):
        """Test adding events to saga."""
        initial_count = len(mem_listener.tree_manager.tree.saga)
        
        for i in range(5):
            mem_listener.process_event(
                content=f"Test event {i}",
                importance_score=0.5,
            )
        
        final_count = len(mem_listener.tree_manager.tree.saga)
        assert final_count == initial_count + 5
        print(f"\n✓ Added 5 events: {initial_count} → {final_count}")
    
    def test_accordion_compression(self, mem_listener):
        """Test that compression triggers at threshold."""
        # Add events beyond threshold
        for i in range(15):
            mem_listener.process_event(
                content=f"Event {i}",
                skip_classification=True,
            )
        
        saga = mem_listener.tree_manager.tree.saga
        from schema import RawEventNode, SummaryNode
        
        raw_count = sum(1 for n in saga if isinstance(n, RawEventNode))
        summary_count = sum(1 for n in saga if isinstance(n, SummaryNode))
        
        print(f"\n✓ Accordion compression:")
        print(f"  Raw events: {raw_count}")
        print(f"  Summaries: {summary_count}")
        print(f"  Total nodes: {len(saga)}")
        
        # Should have compressed
        assert raw_count <= mem_listener.max_raw_nodes, \
            f"Raw events should be capped at {mem_listener.max_raw_nodes}"


# =============================================================================
# TEST SUITE 6: STRESS TEST
# =============================================================================

class TestStressScenarios:
    """Extreme scenarios to test robustness."""
    
    @pytest.mark.asyncio
    async def test_rapid_fire_messages(self, ego_core):
        """Test handling rapid successive messages."""
        messages = ["Hi"] * 10
        
        start = time.perf_counter()
        responses = []
        for msg in messages:
            resp = await ego_core.generate_response_sync(msg)
            responses.append(resp)
        
        elapsed = time.perf_counter() - start
        
        print(f"\n✓ Rapid fire: {len(messages)} messages in {elapsed:.2f}s")
        assert len(responses) == len(messages)
        assert all(r is not None for r in responses)
    
    @pytest.mark.asyncio
    async def test_very_long_input(self, ego_core):
        """Test handling of unusually long input."""
        long_message = "Tell me about " + "your favorite game " * 50
        
        response = await ego_core.generate_response_sync(long_message)
        
        assert response is not None
        print(f"\n✓ Long input ({len(long_message)} chars) handled")
    
    @pytest.mark.asyncio
    async def test_multilingual_input(self, ego_core):
        """Test mixed language inputs."""
        test_cases = [
            "你好，how are you today?",
            "I'm playing 黑暗之魂",
            "こんにちは！",
        ]
        
        for msg in test_cases:
            response = await ego_core.generate_response_sync(msg)
            assert response is not None
            print(f"\n✓ Multilingual: '{msg}' → {response.response[:50]}...")


# =============================================================================
# MAIN TEST RUNNER
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("RTX 4060 Integration Test Suite")
    print("=" * 60)
    
    # Run with verbose output
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "-s",  # Show print statements
    ])
