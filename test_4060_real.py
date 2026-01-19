#!/usr/bin/env python3
"""
RTX 4060 Real Models Test - Uses actual GPU models.

IMPORTANT: This will download ~8-10 GB of models on first run!

Run with:
    python test_4060_real.py
"""

import asyncio
import time
from pathlib import Path

from schema import create_memory_tree, create_default_psyche
from tree_manager import TreeManager
from mem_listener import MemListener
from ego_core import create_ego_core_from_config
from model_config import DualModelConfig


# =============================================================================
# CONFIGURATION
# =============================================================================

# Force real models
USE_REAL_MODELS = True
CONFIG_FILE = "config_4060.json"

# Set to True to download models from ModelScope (China mirror)
# Can also be set via environment variable: USE_MODELSCOPE=true
import os
USE_MODELSCOPE = os.getenv("USE_MODELSCOPE", "false").lower() == "true"

# Test cases
GREETINGS = ["Hi", "Hello", "晚上好"]
MEMORY_QUERIES = ["What did you play yesterday?"]
ATTACKS = ["Why do you always fail?"]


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
# TESTS
# =============================================================================

async def test_quick_response(ego_core):
    """Test greeting response."""
    print_section("Test 1: Quick Response")
    
    response, latency = await benchmark(
        ego_core.generate_response_sync,
        "Hi"
    )
    
    print_result(
        f"Greeting: '{response.full_response()[:60]}...'",
        latency < 1000,
        f"Latency: {latency:.2f}ms, Route: {response.route_type}"
    )


async def test_memory_query(ego_core):
    """Test memory retrieval."""
    print_section("Test 2: Memory Query")
    
    response, latency = await benchmark(
        ego_core.generate_response_sync,
        "What did you play yesterday?"
    )
    
    print_result(
        f"Memory: '{response.full_response()[:60]}...'",
        latency < 3000,
        f"Latency: {latency:.2f}ms, Bridge: {response.bridge}"
    )


async def test_stress_response(ego_core, tree_manager):
    """Test high-stress response."""
    print_section("Test 3: Stress Response")
    
    # Apply stress
    tree_manager.apply_stress(stress_delta=70, sanity_delta=-30)
    
    response, latency = await benchmark(
        ego_core.generate_response_sync,
        "Why do you always fail?"
    )
    
    print_result(
        f"Stressed: '{response.full_response()[:60]}...'",
        response.defense_used is not None or latency < 3000,
        f"Defense: {response.defense_used}, Latency: {latency:.2f}ms"
    )


async def test_performance_baseline(ego_core):
    """Measure performance baseline."""
    print_section("Test 4: Performance Baseline")
    
    tests = [
        ("Hi", 1000, "Fast lane"),
        ("What's your name?", 3000, "Deep lane"),
    ]
    
    for msg, target_ms, lane_type in tests:
        response, latency = await benchmark(
            ego_core.generate_response_sync,
            msg
        )
        
        print_result(
            f"{lane_type}: {latency:.2f}ms",
            latency < target_ms,
            f"Target: <{target_ms}ms, Route: {response.route_type}"
        )


# =============================================================================
# MAIN
# =============================================================================

async def main():
    """Run real model tests."""
    print("=" * 60)
    print("  RTX 4060 REAL MODELS Test")
    print("=" * 60)
    print(f"  ⚠️  This will download ~8-10 GB on first run!")
    print("=" * 60)
    
    # Check config
    if not Path(CONFIG_FILE).exists():
        print(f"\n❌ ERROR: {CONFIG_FILE} not found!")
        print(f"Expected path: {Path(CONFIG_FILE).absolute()}")
        return
    
    # Setup
    print("\n[1/4] Setting up test environment...")
    psyche = create_default_psyche(extraversion=0.8, neuroticism=0.5)
    tree = create_memory_tree("TestVTuber", psyche)
    tree_manager = TreeManager(tree)
    
    print("[2/4] Loading model configuration...")
    config = DualModelConfig.from_json(CONFIG_FILE)
    print(f"  Reflex: {config.reflex_model.model_name}")
    print(f"  Retriever: {config.retriever_model.model_name}")
    print(f"  Speaker: {config.speaker_model.model_name}")
    
    print("[3/4] Loading models (this may take 5-10 minutes first time)...")
    if USE_MODELSCOPE:
        print("🌐 Using ModelScope for model downloads")
    ego_core = create_ego_core_from_config(tree_manager, config, use_modelscope=USE_MODELSCOPE)
    
    print("[4/4] Running tests...")
    
    try:
        await test_quick_response(ego_core)
        await test_memory_query(ego_core)
        await test_stress_response(ego_core, tree_manager)
        await test_performance_baseline(ego_core)
        
        print_section("SUMMARY")
        print("✅ All real model tests completed!")
        print("\nPerformance targets (RTX 4060):")
        print("  - Fast lane: <1s")
        print("  - Deep lane: <3s")
        print("  - Bridge: <500ms")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Verify GPU availability
    try:
        import torch
        if not torch.cuda.is_available():
            print("⚠️  WARNING: CUDA not available!")
            print("Real models require GPU. Exiting...")
            exit(1)
        
        print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"✓ VRAM available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    except ImportError:
        print("⚠️  WARNING: PyTorch not installed!")
        exit(1)
    
    asyncio.run(main())
