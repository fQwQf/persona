"""
Tests for SFT Training Pipeline (Stage 4).

Validates:
1. Data generation utilities
2. Sample format correctness
3. Training script configuration
"""

import pytest
import json
import asyncio
from pathlib import Path

from training.data_gen import (
    DataGenerator,
    ListenerSample,
    SpeakerSample,
    PsychologicalState,
    MockTeacherLLM,
    generate_sample_listener,
    generate_sample_speaker,
    VTUBER_SCENARIOS,
    STREAMER_NAMES,
)


# =============================================================================
# DATA STRUCTURE TESTS
# =============================================================================

class TestPsychologicalState:
    """Test psychological state data structure."""
    
    def test_creation(self):
        state = PsychologicalState(
            stress=50.0,
            sanity=75.0,
            mood="anxious",
            big_five={"O": 0.5, "C": 0.5, "E": 0.5, "A": 0.5, "N": 0.5},
            active_defense="RATIONALIZATION",
        )
        assert state.stress == 50.0
        assert state.active_defense == "RATIONALIZATION"


class TestListenerSample:
    """Test listener sample structure."""
    
    def test_to_training_format(self):
        sample = ListenerSample(
            input_log="[12:00] Streamer won the game!",
            output={
                "impact": "HIGH",
                "valence": "POSITIVE",
                "summary": "Victory celebration",
            }
        )
        
        formatted = sample.to_training_format()
        
        assert formatted["task"] == "listener"
        assert "instruction" in formatted
        assert "[12:00]" in formatted["input"]
        assert "HIGH" in formatted["output"]


class TestSpeakerSample:
    """Test speaker sample structure."""
    
    def test_to_training_format(self):
        state = PsychologicalState(
            stress=80.0,
            sanity=60.0,
            mood="stressed",
            big_five={"O": 0.5, "C": 0.5, "E": 0.5, "A": 0.5, "N": 0.5},
            active_defense="PROJECTION",
        )
        
        sample = SpeakerSample(
            input_log="[12:00] Troll said something mean",
            psychological_state=state,
            output={
                "reflex": "What?!",
                "defense_thought": "They're just jealous.",
                "response": "Whatever, I don't care.",
            }
        )
        
        formatted = sample.to_training_format()
        
        assert formatted["task"] == "speaker"
        assert "Stress: 80" in formatted["input"]
        assert "PROJECTION" in formatted["input"]
        assert "reflex" in formatted["output"]


# =============================================================================
# SAMPLE GENERATOR TESTS
# =============================================================================

class TestSampleGenerators:
    """Test convenience sample generators."""
    
    def test_generate_sample_listener(self):
        sample = generate_sample_listener()
        
        assert "input_log" in sample
        assert "expected_output" in sample
        assert sample["expected_output"]["impact"] in ["HIGH", "MEDIUM", "LOW"]
    
    def test_generate_sample_speaker(self):
        sample = generate_sample_speaker()
        
        assert "input_log" in sample
        assert "state" in sample
        assert "stress" in sample["state"]
        assert "mood" in sample["state"]


# =============================================================================
# DATA GENERATOR TESTS
# =============================================================================

class TestDataGenerator:
    """Test DataGenerator class."""
    
    def test_init(self):
        gen = DataGenerator()
        assert gen.teacher is not None
    
    def test_generate_log(self):
        gen = DataGenerator()
        log, scenario = gen._generate_log()
        
        assert len(log) > 0
        assert scenario in VTUBER_SCENARIOS
        # Check template variables were replaced
        assert "{time}" not in log
        assert "{streamer}" not in log
    
    def test_generate_state(self):
        gen = DataGenerator()
        scenario = {
            "stress_range": (60, 80),
            "valence": "NEGATIVE",
        }
        
        state = gen._generate_state(scenario)
        
        assert 60 <= state.stress <= 80
        assert state.mood in ["stressed", "anxious", "neutral"]
    
    @pytest.mark.asyncio
    async def test_generate_listener_sample(self):
        gen = DataGenerator(teacher=MockTeacherLLM())
        sample = await gen.generate_listener_sample()
        
        assert isinstance(sample, ListenerSample)
        assert len(sample.input_log) > 0
        assert "impact" in sample.output
    
    @pytest.mark.asyncio
    async def test_generate_speaker_sample(self):
        gen = DataGenerator(teacher=MockTeacherLLM())
        sample = await gen.generate_speaker_sample()
        
        assert isinstance(sample, SpeakerSample)
        assert sample.psychological_state is not None
        assert "reflex" in sample.output


class TestMockTeacherLLM:
    """Test mock teacher responses."""
    
    @pytest.mark.asyncio
    async def test_listener_response(self):
        llm = MockTeacherLLM()
        response = await llm.generate("Classify this for the listener task")
        
        data = json.loads(response)
        assert "impact" in data
        assert data["impact"] in ["HIGH", "MEDIUM", "LOW"]
    
    @pytest.mark.asyncio
    async def test_speaker_response(self):
        llm = MockTeacherLLM()
        response = await llm.generate("Generate a speaker response")
        
        data = json.loads(response)
        assert "reflex" in data
        assert "response" in data


# =============================================================================
# SCENARIO TESTS
# =============================================================================

class TestScenarios:
    """Test scenario templates."""
    
    def test_scenarios_have_required_fields(self):
        for scenario in VTUBER_SCENARIOS:
            assert "category" in scenario
            assert "log_template" in scenario
            assert "stress_range" in scenario
            assert "valence" in scenario
            
            # Validate stress range
            assert scenario["stress_range"][0] <= scenario["stress_range"][1]
            assert 0 <= scenario["stress_range"][0] <= 100
            assert 0 <= scenario["stress_range"][1] <= 100
    
    def test_scenario_categories(self):
        categories = set(s["category"] for s in VTUBER_SCENARIOS)
        
        # Should have diverse categories
        assert len(categories) >= 4
        
        # Should include gaming and chat
        category_str = " ".join(categories)
        assert "gaming" in category_str or "chat" in category_str


# =============================================================================
# JSONL OUTPUT TESTS
# =============================================================================

class TestOutputFormat:
    """Test JSONL output format."""
    
    def test_listener_jsonl_format(self):
        sample = ListenerSample(
            input_log="Test log",
            output={"impact": "HIGH", "summary": "Test"},
        )
        
        formatted = sample.to_training_format()
        
        # Should be JSON-serializable
        json_str = json.dumps(formatted)
        parsed = json.loads(json_str)
        
        assert parsed == formatted
    
    def test_speaker_jsonl_format(self):
        state = PsychologicalState(
            stress=50, sanity=75, mood="neutral",
            big_five={}, active_defense=None,
        )
        sample = SpeakerSample(
            input_log="Test log",
            psychological_state=state,
            output={"reflex": "Hmm", "response": "OK"},
        )
        
        formatted = sample.to_training_format()
        
        # Should be JSON-serializable
        json_str = json.dumps(formatted)
        parsed = json.loads(json_str)
        
        assert parsed == formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
