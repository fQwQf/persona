#!/usr/bin/env python3
"""
Quick 4060 Test: Fast validation without pytest.

Run with:
    python test_4060_quick.py
"""

import asyncio
import time
from pathlib import Path

from schema import create_memory_tree, create_default_psyche
from tree_manager import TreeManager
from mem_listener import MemListener
from ego_core import AdaptiveEgoCore, CognitiveRouter, MockAsyncLLM, MockVectorSearch
from model_config import DualModelConfig


# =============================================================================
# TEST CONFIGURATION
# =============================================================================

# Set to True to use real models (requires GPU)
USE_REAL_MODELS = False

# Set to True to download models from ModelScope (China mirror)
# Can also be set via environment variable: USE_MODELSCOPE=true
import os
USE_MODELSCOPE = os.getenv("USE_MODELSCOPE", "false").lower() == "true"

# Test cases
GREETINGS = ["Hi", "Hello", "晚上好", "LOL", "Thanks"]
MEMORY_QUERIES = ["What did you play yesterday?", "Remember that boss fight?"]
ATTACKS = ["Why do you always fail?", "You suck at this"]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def print_section(title):
    """Print a section divider."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def print_result(test_name, passed, details=""):
    """Print test result."""
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status} | {test_name}")
    if details:
        print(f"         {details}")


async def benchmark(func, *args, **kwargs):
    """Benchmark async function."""
    start = time.perf_counter()
    result = await func(*args, **kwargs)
    elapsed = (time.perf_counter() - start) * 1000
    return result, elapsed


# =============================================================================
# TEST FUNCTIONS
# =============================================================================

async def test_basic_chat(ego_core):
    """Test basic chatting functionality."""
    print_section("TEST 1: Basic Chat")
    
    test_cases = [
        ("Hi", "DIRECT"),
        ("How are you?", "REFLECTIVE"),
        ("What's your favorite game?", "REFLECTIVE"),
    ]
    
    for msg, expected_route in test_cases:
        response = await ego_core.generate_response_sync(msg)
        passed = response.route_type in [expected_route, "SIMPLE", "MEMORY"]
        
        print_result(
            f"'{msg}' → {response.route_type}",
            passed,
            f"Response: {response.full_response()[:60]}..."
        )


async def test_routing_accuracy(ego_core):
    """Test cognitive routing."""
    print_section("TEST 2: Routing Accuracy")
    
    # Test greetings → DIRECT
    direct_count = 0
    for msg in GREETINGS:
        response = await ego_core.generate_response_sync(msg)
        if response.route_type in ["DIRECT", "SIMPLE"]:
            direct_count += 1
    
    print_result(
        "Greetings → Fast Lane",
        direct_count >= len(GREETINGS) * 0.8,
        f"{direct_count}/{len(GREETINGS)} correct"
    )
    
    # Test memory → REFLECTIVE
    reflective_count = 0
    for msg in MEMORY_QUERIES:
        response = await ego_core.generate_response_sync(msg)
        if response.route_type in ["REFLECTIVE", "MEMORY"]:
            reflective_count += 1
    
    print_result(
        "Memory queries → Deep Lane",
        reflective_count >= len(MEMORY_QUERIES) * 0.8,
        f"{reflective_count}/{len(MEMORY_QUERIES)} correct"
    )


async def test_performance(ego_core):
    """Test performance benchmarks."""
    print_section("TEST 3: Performance")
    
    # Bridge latency
    response, bridge_time = await benchmark(
        ego_core.generate_response_sync,
        "What happened earlier?"
    )
    print_result(
        "Bridge latency <500ms",
        response.bridge_latency_ms < 500 if response.bridge else True,
        f"{response.bridge_latency_ms:.2f}ms"
    )
    
    # Fast lane latency
    response, fast_time = await benchmark(
        ego_core.generate_response_sync,
        "Hi"
    )
    print_result(
        "Fast Lane <1s",
        fast_time < 1000,
        f"{fast_time:.2f}ms"
    )
    
    # Deep lane latency (relaxed for mock)
    response, deep_time = await benchmark(
        ego_core.generate_response_sync,
        "Tell me about your experience"
    )
    print_result(
        "Deep Lane <3s",
        deep_time < 3000,
        f"{deep_time:.2f}ms"
    )


async def test_personality_states(tree_manager, ego_core):
    """Test personality state effects."""
    print_section("TEST 4: Personality States")
    
    # Calm state
    tree_manager.tree.psyche.current.stress_meter = 10
    response_calm = await ego_core.generate_response_sync("Hi")
    
    # Angry state
    tree_manager.tree.psyche.current.stress_meter = 95
    tree_manager.tree.psyche.current.sanity = 30
    response_angry = await ego_core.generate_response_sync("Hi")
    
    print_result(
        "State affects responses",
        response_calm.response != response_angry.response,
        f"Calm: '{response_calm.response[:40]}...'\n         Angry: '{response_angry.response[:40]}...'"
    )
    
    # Test rubber band recovery
    initial_drift = tree_manager.tree.psyche.get_personality_drift()
    tree_manager.tick_recovery(time_units=5.0)
    final_drift = tree_manager.tree.psyche.get_personality_drift()
    
    print_result(
        "Rubber band recovery",
        final_drift < initial_drift,
        f"Drift: {initial_drift:.3f} → {final_drift:.3f}"
    )


def test_memory_compression(mem_listener):
    """Test Accordion compression."""
    print_section("TEST 5: Memory Compression")
    
    initial_count = len(mem_listener.tree_manager.tree.saga)
    
    # Add 15 events
    for i in range(15):
        mem_listener.process_event(f"Event {i}", skip_classification=True)
    
    from schema import RawEventNode, SummaryNode
    saga = mem_listener.tree_manager.tree.saga
    raw_count = sum(1 for n in saga if isinstance(n, RawEventNode))
    summary_count = sum(1 for n in saga if isinstance(n, SummaryNode))
    
    print_result(
        "Compression triggered",
        summary_count > 0,
        f"{raw_count} raw + {summary_count} summaries"
    )
    
    print_result(
        "Raw events capped",
        raw_count <= mem_listener.max_raw_nodes,
        f"{raw_count}/{mem_listener.max_raw_nodes} max"
    )


async def test_stress_scenarios(ego_core):
    """Test edge cases."""
    print_section("TEST 6: Stress Scenarios")
    
    # Rapid fire
    start = time.perf_counter()
    for _ in range(5):
        await ego_core.generate_response_sync("Hi")
    rapid_time = time.perf_counter() - start
    
    print_result(
        "Rapid fire (5 messages)",
        rapid_time < 10,
        f"{rapid_time:.2f}s total"
    )
    
    # Long input
    long_msg = "Tell me " + "about your game " * 30
    response = await ego_core.generate_response_sync(long_msg)
    
    print_result(
        "Long input handling",
        response is not None,
        f"{len(long_msg)} chars processed"
    )
    
    # Multilingual
    response = await ego_core.generate_response_sync("你好！How are you?")
    
    print_result(
        "Multilingual input",
        response is not None,
        f"Response: {response.response[:40]}..."
    )


# =============================================================================
# MAIN TEST RUNNER
# =============================================================================

async def main():
    """Run all tests."""
    print("=" * 60)
    print("  RTX 4060 Quick Test Suite")
    print("=" * 60)
    print(f"  Using {'REAL MODELS' if USE_REAL_MODELS else 'MOCK MODELS'}")
    print("=" * 60)
    
    # Setup
    psyche = create_default_psyche(
        extraversion=0.8,
        neuroticism=0.5,
    )
    tree = create_memory_tree("TestVTuber", psyche)
    tree_manager = TreeManager(tree)
    mem_listener = MemListener(tree_manager)
    
    if USE_REAL_MODELS:
        from ego_core import create_ego_core_from_config
        config = DualModelConfig.from_json("config_4060.json")
        ego_core = create_ego_core_from_config(tree_manager, config, use_modelscope=USE_MODELSCOPE)
        if USE_MODELSCOPE:
            print("🌐 Using ModelScope for model downloads")
    else:
        router = CognitiveRouter(use_rules=True)
        ego_core = AdaptiveEgoCore(
            tree_manager=tree_manager,
            router=router,
            speaker_llm=MockAsyncLLM(),
            retriever_llm=MockAsyncLLM(),
            vector_search=MockVectorSearch(),
        )
    
    # Run tests
    try:
        await test_basic_chat(ego_core)
        await test_routing_accuracy(ego_core)
        await test_performance(ego_core)
        await test_personality_states(tree_manager, ego_core)
        test_memory_compression(mem_listener)
        await test_stress_scenarios(ego_core)
        
        print_section("SUMMARY")
        print("All tests completed! Check results above.")
        print("\nTo test with REAL models:")
        print("1. Set USE_REAL_MODELS = True")
        print("2. Ensure config_4060.json exists")
        print("3. Run: python test_4060_quick.py")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
