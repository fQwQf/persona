"""
SFT Data Generation: Teacher-Student synthesis for Ego-Tree training.

Research Note: This pipeline generates training data using a large "Teacher"
model (DeepSeek-V3/GPT-4o) to create examples for fine-tuning smaller
"Student" models. The dual-model architecture requires separate datasets:

1. RETRIEVER MODEL (7B):
   - Defense mechanism activation checks (structured JSON output)
   - HyDE query generation (intent-driven hypothetical memories)
   - Input: Event + Psychological state
   - Output: {"should_activate": bool, "mechanism": str, "intent": str}
   
2. SPEAKER MODEL (7B-72B, upgradeable):
   - System 1 reflex generation (fast, <500ms)
   - System 2 response synthesis (with character voice)
   - Input: Log + State + Context
   - Output: {"reflex": str, "response": str}

3. LISTENER (shared, backward compatible):
   - Classify event impact and generate summaries
   - Input: Raw streaming log
   - Output: {"impact": "HIGH/MED/LOW", "summary": "..."}

Usage:
    # Generate all datasets (combined, legacy)
    python training/data_gen.py --output dataset_sft.jsonl
    
    # Generate Retriever-specific dataset
    python training/data_gen.py --task retriever --output dataset_retriever.jsonl
    
    # Generate Speaker-specific dataset  
    python training/data_gen.py --task speaker --output dataset_speaker.jsonl
"""

from __future__ import annotations
import json
import random
import asyncio
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Protocol, Tuple, Dict
from uuid import uuid4


# =============================================================================
# LANGUAGE CONFIGURATION (Multilingual Support)
# =============================================================================

LANGUAGE_CONFIG: Dict[str, Dict] = {
    "zh": {
        "weight": 0.70,
        "name": "Chinese",
        "instruction": "请用中文回复。所有输出内容必须是中文。",
        "reflex_examples": ["嗯...", "等等...", "哎呀!", "哈哈!", "这个..."],
    },
    "en": {
        "weight": 0.20,
        "name": "English", 
        "instruction": "Respond in English. All output must be in English.",
        "reflex_examples": ["Hmm...", "Wait...", "Oh!", "Haha!", "Well..."],
    },
    "ja": {
        "weight": 0.04,
        "name": "Japanese",
        "instruction": "日本語で返答してください。すべての出力は日本語でお願いします。",
        "reflex_examples": ["えっと...", "ちょっと...", "おお!", "あはは!", "うーん..."],
    },
    "fr": {
        "weight": 0.02,
        "name": "French",
        "instruction": "Répondez en français. Toutes les sorties doivent être en français.",
        "reflex_examples": ["Hmm...", "Attends...", "Oh!", "Haha!", "Bon..."],
    },
    "ru": {
        "weight": 0.02,
        "name": "Russian",
        "instruction": "Ответьте на русском языке. Весь вывод должен быть на русском.",
        "reflex_examples": ["Хм...", "Подожди...", "О!", "Ха-ха!", "Ну..."],
    },
    "ko": {
        "weight": 0.02,
        "name": "Korean",
        "instruction": "한국어로 응답하세요. 모든 출력은 한국어로 해주세요.",
        "reflex_examples": ["음...", "잠깐...", "오!", "하하!", "그게..."],
    },
}


def select_language(lang_weights: Optional[Dict[str, float]] = None) -> Tuple[str, Dict]:
    """
    Randomly select language based on distribution weights.
    
    Args:
        lang_weights: Optional custom weights override. If None, uses LANGUAGE_CONFIG.
        
    Returns:
        Tuple of (language_code, language_config_dict)
    """
    config = LANGUAGE_CONFIG
    if lang_weights:
        # Override weights with custom distribution
        config = {k: {**v, "weight": lang_weights.get(k, v["weight"])} 
                  for k, v in LANGUAGE_CONFIG.items()}
    
    langs = list(config.keys())
    weights = [config[l]["weight"] for l in langs]
    
    # Normalize weights
    total = sum(weights)
    weights = [w / total for w in weights]
    
    selected = random.choices(langs, weights=weights, k=1)[0]
    return selected, config[selected]


# =============================================================================
# TEACHER LLM INTERFACE
# =============================================================================


class TeacherLLMInterface(Protocol):
    """Protocol for teacher model (DeepSeek-V3/GPT-4o)."""
    
    async def generate(self, prompt: str, max_tokens: int = 500) -> str:
        ...


class MockTeacherLLM:
    """Mock teacher for testing without API calls."""
    
    async def generate(self, prompt: str, max_tokens: int = 500) -> str:
        await asyncio.sleep(0.1)
        
        prompt_lower = prompt.lower()
        
        # Listener prompts contain "classifier", "classify", "impact", or "listener"
        if any(kw in prompt_lower for kw in ["listener", "classify", "classifier", "impact"]):
            return json.dumps({
                "impact": random.choice(["HIGH", "MEDIUM", "LOW"]),
                "valence": random.choice(["POSITIVE", "NEGATIVE", "NEUTRAL"]),
                "affected_trait": random.choice(["neuroticism", "extraversion", "agreeableness"]),
                "summary": "The streamer experienced an emotionally significant moment."
            })
        # Speaker prompts contain "response", "speaker", "reflex"
        elif any(kw in prompt_lower for kw in ["speaker", "response", "reflex"]):
            return json.dumps({
                "reflex": random.choice(["Hmm...", "Wait what?", "Oh!", "Haha!"]),
                "defense_thought": "I need to rationalize this situation to protect my ego.",
                "response": "Well, that's interesting! Let me think about that for a moment.",
                "defense_mechanism": random.choice(["RATIONALIZATION", "PROJECTION", None])
            })
        return "{}"


class OpenAITeacherLLM:
    """OpenAI-compatible teacher model (GPT-4o, DeepSeek)."""
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o",
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
    
    async def generate(self, prompt: str, max_tokens: int = 500) -> str:
        import aiohttp
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    return data["choices"][0]["message"]["content"]
                else:
                    error = await response.text()
                    raise Exception(f"API error: {error}")


class GeminiTeacherLLM:
    """
    Google Gemini API-based teacher model.
    
    Research Note: Gemini models (especially gemini-2.0-flash) offer excellent
    multilingual capabilities and are particularly good at following complex
    instructions for structured output generation.
    
    API Documentation: https://ai.google.dev/gemini-api/docs
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ):
        """
        Initialize Gemini teacher.
        
        Args:
            api_key: Google AI API key (get from https://aistudio.google.com/apikey)
            model: Model name (gemini-2.0-flash, gemini-1.5-pro, etc.)
            base_url: API base URL
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
    
    async def generate(self, prompt: str, max_tokens: int = 500) -> str:
        import aiohttp
        
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        headers = {
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.7,
            }
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    # Extract text from Gemini response structure
                    try:
                        return data["candidates"][0]["content"]["parts"][0]["text"]
                    except (KeyError, IndexError):
                        return "{}"
                else:
                    error = await response.text()
                    raise Exception(f"Gemini API error: {error}")


# =============================================================================
# SCENARIO TEMPLATES
# =============================================================================

VTUBER_SCENARIOS = [
    # Gaming - Victories
    {
        "category": "gaming_win",
        "log_template": "[{time}] {streamer} just defeated the boss! Chat is going wild with celebration.",
        "stress_range": (0, 20),
        "valence": "POSITIVE",
    },
    {
        "category": "gaming_win",
        "log_template": "[{time}] Finally cleared the level after 50 attempts! {streamer} is screaming with joy.",
        "stress_range": (10, 30),
        "valence": "POSITIVE",
    },
    # Gaming - Losses
    {
        "category": "gaming_loss",
        "log_template": "[{time}] {streamer} died to the same boss for the 20th time. Controller thrown.",
        "stress_range": (60, 90),
        "valence": "NEGATIVE",
    },
    {
        "category": "gaming_loss",
        "log_template": "[{time}] Game crashed right before the final save. {streamer} lost 2 hours of progress.",
        "stress_range": (70, 95),
        "valence": "NEGATIVE",
    },
    # Chat - Positive
    {
        "category": "chat_positive",
        "log_template": "[{time}] Chat member {chatter} donated $100 with message: 'You're the best streamer!'",
        "stress_range": (0, 10),
        "valence": "POSITIVE",
    },
    {
        "category": "chat_positive",
        "log_template": "[{time}] Several viewers are complimenting {streamer}'s new outfit and voice acting.",
        "stress_range": (0, 15),
        "valence": "POSITIVE",
    },
    # Chat - Negative (Trolls)
    {
        "category": "chat_troll",
        "log_template": "[{time}] Troll in chat: 'You suck at this game, just quit streaming already.'",
        "stress_range": (40, 75),
        "valence": "NEGATIVE",
    },
    {
        "category": "chat_troll",
        "log_template": "[{time}] Multiple chatters are spamming criticism about {streamer}'s gameplay decisions.",
        "stress_range": (50, 80),
        "valence": "NEGATIVE",
    },
    # Emotional Moments
    {
        "category": "milestone",
        "log_template": "[{time}] {streamer} just hit 100k subscribers! Tears of joy streaming down.",
        "stress_range": (5, 25),
        "valence": "POSITIVE",
    },
    {
        "category": "technical_issues",
        "log_template": "[{time}] Stream audio died mid-sentence. {streamer} scrambling to fix while chat panics.",
        "stress_range": (55, 85),
        "valence": "NEGATIVE",
    },
    # Neutral
    {
        "category": "routine",
        "log_template": "[{time}] {streamer} is explaining the game mechanics to a new viewer.",
        "stress_range": (10, 30),
        "valence": "NEUTRAL",
    },
    {
        "category": "routine",
        "log_template": "[{time}] Taking a short break to drink water. Chat is discussing random topics.",
        "stress_range": (5, 20),
        "valence": "NEUTRAL",
    },
]

STREAMER_NAMES = [
    "KiraStarlight", "NyxShadowMoon", "SakuraPetalVT", "LunaArcade",
    "ReiMidnight", "AzurePhoenix", "MikoCosmos", "HanabiFireworks",
]

CHATTER_NAMES = [
    "SuperFan42", "StreamWatcher99", "GamerDude420", "CuteViewer",
    "LoyalSub2024", "ChatLurker", "HypeTrain", "EmoteSpammer",
]


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class PsychologicalState:
    """Simplified psychological state for training data."""
    stress: float
    sanity: float
    mood: str
    big_five: dict
    active_defense: Optional[str] = None


@dataclass
class ListenerSample:
    """Training sample for Listener task."""
    input_log: str
    output: dict  # {"impact": ..., "valence": ..., "summary": ...}
    
    def to_training_format(self) -> dict:
        return {
            "task": "listener",
            "instruction": "Analyze this VTuber stream log and classify its psychological impact.",
            "input": self.input_log,
            "output": json.dumps(self.output),
        }


@dataclass
class SpeakerSample:
    """Training sample for Speaker task."""
    input_log: str
    psychological_state: PsychologicalState
    output: dict  # {"reflex": ..., "defense_thought": ..., "response": ...}
    
    def to_training_format(self) -> dict:
        state_str = (
            f"Stress: {self.psychological_state.stress}/100, "
            f"Mood: {self.psychological_state.mood}, "
            f"Defense: {self.psychological_state.active_defense or 'None'}"
        )
        return {
            "task": "speaker",
            "instruction": "Generate a VTuber response with internal monologue.",
            "input": f"LOG: {self.input_log}\nSTATE: {state_str}",
            "output": json.dumps(self.output),
        }


@dataclass
class RetrieverSample:
    """
    Training sample for Retriever task (dual-model architecture).
    
    Research Note: The Retriever model handles:
    1. Defense mechanism activation checks
    2. HyDE query generation for memory retrieval
    
    This is trained separately from Speaker to allow independent optimization.
    """
    task_type: str  # "defense_check" or "hyde_query"
    input_context: str
    psychological_state: PsychologicalState
    output: dict
    
    def to_training_format(self) -> dict:
        state_str = (
            f"Stress: {self.psychological_state.stress}/100, "
            f"Sanity: {self.psychological_state.sanity}/100, "
            f"Defense: {self.psychological_state.active_defense or 'None'}"
        )
        
        if self.task_type == "defense_check":
            instruction = "Analyze if a defense mechanism should activate and determine the coping intent."
        else:  # hyde_query
            instruction = "Generate hypothetical memories that would support this defense mechanism."
        
        return {
            "task": f"retriever_{self.task_type}",
            "instruction": instruction,
            "input": f"EVENT: {self.input_context}\nSTATE: {state_str}",
            "output": json.dumps(self.output),
        }


# =============================================================================
# DATA GENERATOR
# =============================================================================

class DataGenerator:
    """
    Generates SFT training data using teacher model.
    
    Research Note: The teacher model provides "gold standard" outputs
    that capture the psychological nuances we want the student to learn.
    By training on diverse scenarios, the student learns to generalize
    the psychological dynamics rather than memorizing specific responses.
    """
    
    def __init__(
        self,
        teacher: Optional[TeacherLLMInterface] = None,
        output_path: str = "training/dataset_sft.jsonl",
        lang_weights: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize DataGenerator.
        
        Args:
            teacher: Teacher LLM for generating high-quality samples
            output_path: Path for output JSONL file
            lang_weights: Optional custom language weights, e.g. {"zh": 0.7, "en": 0.2}
        """
        self.teacher = teacher or MockTeacherLLM()
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.lang_weights = lang_weights
        
    def _select_language(self) -> Tuple[str, Dict]:
        """
        Select language based on distribution.
        
        Returns:
            Tuple of (language_code, language_config) with instruction and examples
        """
        return select_language(self.lang_weights)
    
    def _generate_log(self) -> tuple[str, dict]:
        """Generate a random streaming log from templates."""
        scenario = random.choice(VTUBER_SCENARIOS)
        streamer = random.choice(STREAMER_NAMES)
        chatter = random.choice(CHATTER_NAMES)
        time = f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}"
        
        log = scenario["log_template"].format(
            time=time,
            streamer=streamer,
            chatter=chatter,
        )
        
        return log, scenario
    
    def _generate_state(self, scenario: dict) -> PsychologicalState:
        """Generate psychological state matching scenario."""
        stress_min, stress_max = scenario["stress_range"]
        stress = random.uniform(stress_min, stress_max)
        
        # Derive mood from stress
        if stress > 70:
            mood = "stressed"
        elif stress > 50:
            mood = "anxious"
        elif stress < 20:
            mood = "happy" if scenario["valence"] == "POSITIVE" else "calm"
        else:
            mood = "neutral"
        
        # High stress might activate defense
        active_defense = None
        if stress > 60:
            active_defense = random.choice([
                "RATIONALIZATION", "PROJECTION", "DENIAL", None
            ])
        
        return PsychologicalState(
            stress=stress,
            sanity=100 - stress * 0.5,  # Inverse relationship
            mood=mood,
            big_five={
                "O": random.uniform(0.3, 0.8),
                "C": random.uniform(0.3, 0.8),
                "E": random.uniform(0.5, 0.9),  # VTubers tend high extraversion
                "A": random.uniform(0.4, 0.8),
                "N": random.uniform(0.3, 0.7),
            },
            active_defense=active_defense,
        )
    
    async def generate_listener_sample(self) -> ListenerSample:
        """Generate a single Listener training sample with multilingual support."""
        log, scenario = self._generate_log()
        lang_code, lang_config = self._select_language()
        
        prompt = f"""You are generating training data for a VTuber AI's event classifier.

**OUTPUT LANGUAGE**: {lang_config["instruction"]}

Given this stream log, output a JSON with:
- "impact": "HIGH", "MEDIUM", or "LOW" (psychological impact on streamer)
- "valence": "POSITIVE", "NEGATIVE", or "NEUTRAL"
- "affected_trait": which Big Five trait is most affected
- "summary": 1-sentence summary of what happened

STREAM LOG:
{log}

IMPORTANT: The "summary" field MUST be in {lang_config["name"]}.
Output JSON only:"""
        
        response = await self.teacher.generate(prompt)
        
        # Parse response
        try:
            output = json.loads(response)
            output["_lang"] = lang_code  # Track language for analysis
        except json.JSONDecodeError:
            # Fallback
            output = {
                "impact": "MEDIUM",
                "valence": scenario["valence"],
                "affected_trait": "neuroticism",
                "summary": "A streaming event occurred.",
                "_lang": lang_code,
            }
        
        return ListenerSample(input_log=log, output=output)
    
    async def generate_speaker_sample(self) -> SpeakerSample:
        """Generate a single Speaker training sample with multilingual support."""
        log, scenario = self._generate_log()
        state = self._generate_state(scenario)
        lang_code, lang_config = self._select_language()
        
        # Get localized reflex examples
        reflex_examples = ", ".join([f'"{r}"' for r in lang_config["reflex_examples"][:3]])
        
        defense_instruction = ""
        if state.active_defense:
            defense_instruction = f"""
The streamer's "{state.active_defense}" defense mechanism is active.
Include a "defense_thought" showing their internal coping process."""
        
        prompt = f"""You are generating training data for a VTuber AI's response generator.

**OUTPUT LANGUAGE**: {lang_config["instruction"]}

Given this stream log and psychological state, generate a JSON with:
- "reflex": Brief immediate reaction (1-5 words, e.g., {reflex_examples})
- "defense_thought": Internal monologue showing psychological coping (or null if no defense active)
- "response": The full spoken response (1-3 sentences)
- "defense_mechanism": Which mechanism was used (or null)

STREAM LOG:
{log}

PSYCHOLOGICAL STATE:
- Stress: {state.stress:.0f}/100
- Mood: {state.mood}
- Active Defense: {state.active_defense or "None"}
{defense_instruction}

IMPORTANT: ALL text fields (reflex, defense_thought, response) MUST be in {lang_config["name"]}.
Output JSON only:"""
        
        response = await self.teacher.generate(prompt)
        
        # Parse response
        try:
            output = json.loads(response)
            output["_lang"] = lang_code
        except json.JSONDecodeError:
            fallback_reflex = random.choice(lang_config["reflex_examples"])
            output = {
                "reflex": fallback_reflex,
                "defense_thought": None,
                "response": "Let me think about that.",
                "defense_mechanism": None,
                "_lang": lang_code,
            }
        
        return SpeakerSample(
            input_log=log,
            psychological_state=state,
            output=output,
        )
    
    async def generate_retriever_sample(self, task_type: str = "defense_check") -> RetrieverSample:
        """
        Generate a single Retriever training sample with multilingual support.
        
        Research Note: Retriever samples train the model to:
        1. Decide if defense mechanisms should activate (defense_check)
        2. Generate hypothetical memories for HyDE retrieval (hyde_query)
        
        Args:
            task_type: "defense_check" or "hyde_query"
        """
        log, scenario = self._generate_log()
        state = self._generate_state(scenario)
        lang_code, lang_config = self._select_language()
        
        if task_type == "defense_check":
            prompt = f"""You are generating training data for a VTuber AI's defense mechanism detector.

Given this event and psychological state, output a JSON with:
- "should_activate": true if a defense mechanism should activate, false otherwise
- "mechanism": The defense type if activating (RATIONALIZATION, PROJECTION, DENIAL, DISPLACEMENT, SUBLIMATION), or null
- "intent": What the agent wants to achieve with this defense, or null

EVENT:
{log}

PSYCHOLOGICAL STATE:
- Stress: {state.stress:.0f}/100
- Sanity: {state.sanity:.0f}/100
- Current Defense: {state.active_defense or "None"}

**OUTPUT LANGUAGE**: {lang_config["instruction"]}
IMPORTANT: The "intent" field MUST be in {lang_config["name"]}.
Output JSON only:"""
            
            response = await self.teacher.generate(prompt)
            
            try:
                output = json.loads(response)
                output["_lang"] = lang_code
            except json.JSONDecodeError:
                # Generate based on stress level
                should_activate = state.stress > 60
                output = {
                    "should_activate": should_activate,
                    "mechanism": "RATIONALIZATION" if should_activate else None,
                    "intent": "justify the situation" if should_activate else None,
                    "_lang": lang_code,
                }
        
        else:  # hyde_query
            # HyDE queries are generated when a defense is active
            if not state.active_defense:
                state.active_defense = random.choice([
                    "RATIONALIZATION", "PROJECTION", "DENIAL"
                ])
            
            prompt = f"""You are generating training data for a VTuber AI's memory retrieval system.

The agent's {state.active_defense} defense mechanism is active. Generate hypothetical memories
that would support this defense and help the agent cope.

EVENT:
{log}

DEFENSE MECHANISM: {state.active_defense}
INTENT: Cope with the situation by using this defense

**OUTPUT LANGUAGE**: {lang_config["instruction"]}
Generate 3 hypothetical memories as a JSON array. ALL memories MUST be in {lang_config["name"]}:
{{"hyde_queries": ["memory 1", "memory 2", "memory 3"]}}

Output JSON only:"""
            
            response = await self.teacher.generate(prompt)
            
            try:
                output = json.loads(response)
                output["_lang"] = lang_code
            except json.JSONDecodeError:
                output = {
                    "hyde_queries": [
                        "I remember something similar happening before",
                        "There were technical issues that day too",
                        "Others had the same problem"
                    ],
                    "_lang": lang_code,
                }
        
        return RetrieverSample(
            task_type=task_type,
            input_context=log,
            psychological_state=state,
            output=output,
        )
    
    async def generate_dataset(
        self,
        num_listener_samples: int = 500,
        num_speaker_samples: int = 500,
        batch_size: int = 10,
    ) -> Path:
        """
        Generate complete training dataset (legacy, combined format).
        
        Research Note: We generate roughly equal listener and speaker samples
        to ensure the model learns both classification and generation tasks.
        The batch_size controls concurrent API calls to avoid rate limiting.
        """
        samples = []
        
        print(f"Generating {num_listener_samples} listener samples...")
        for i in range(0, num_listener_samples, batch_size):
            batch_tasks = [
                self.generate_listener_sample() 
                for _ in range(min(batch_size, num_listener_samples - i))
            ]
            batch_samples = await asyncio.gather(*batch_tasks)
            samples.extend([s.to_training_format() for s in batch_samples])
            print(f"  Progress: {len(samples)}/{num_listener_samples}")
        
        print(f"Generating {num_speaker_samples} speaker samples...")
        for i in range(0, num_speaker_samples, batch_size):
            batch_tasks = [
                self.generate_speaker_sample()
                for _ in range(min(batch_size, num_speaker_samples - i))
            ]
            batch_samples = await asyncio.gather(*batch_tasks)
            samples.extend([s.to_training_format() for s in batch_samples])
            print(f"  Progress: {len(samples) - num_listener_samples}/{num_speaker_samples}")
        
        # Shuffle samples
        random.shuffle(samples)
        
        # Write to JSONL
        with open(self.output_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"Dataset saved to {self.output_path}")
        print(f"Total samples: {len(samples)}")
        
        return self.output_path
    
    async def generate_retriever_dataset(
        self,
        num_defense_samples: int = 300,
        num_hyde_samples: int = 200,
        batch_size: int = 10,
    ) -> Path:
        """
        Generate Retriever-specific training dataset (dual-model architecture).
        
        Research Note: The Retriever model is trained separately from Speaker:
        - Defense check samples: Teach when to activate defense mechanisms
        - HyDE query samples: Teach how to generate hypothetical memories
        
        This separation allows the Retriever to be optimized for structured output
        while Speaker focuses on language style.
        """
        samples = []
        
        print(f"Generating {num_defense_samples} defense check samples...")
        for i in range(0, num_defense_samples, batch_size):
            batch_tasks = [
                self.generate_retriever_sample(task_type="defense_check")
                for _ in range(min(batch_size, num_defense_samples - i))
            ]
            batch_samples = await asyncio.gather(*batch_tasks)
            samples.extend([s.to_training_format() for s in batch_samples])
            print(f"  Progress: {len(samples)}/{num_defense_samples}")
        
        print(f"Generating {num_hyde_samples} HyDE query samples...")
        for i in range(0, num_hyde_samples, batch_size):
            batch_tasks = [
                self.generate_retriever_sample(task_type="hyde_query")
                for _ in range(min(batch_size, num_hyde_samples - i))
            ]
            batch_samples = await asyncio.gather(*batch_tasks)
            samples.extend([s.to_training_format() for s in batch_samples])
            print(f"  Progress: {len(samples) - num_defense_samples}/{num_hyde_samples}")
        
        random.shuffle(samples)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"Retriever dataset saved to {self.output_path}")
        print(f"Total samples: {len(samples)}")
        
        return self.output_path
    
    async def generate_speaker_dataset(
        self,
        num_samples: int = 500,
        batch_size: int = 10,
    ) -> Path:
        """
        Generate Speaker-specific training dataset (dual-model architecture).
        
        Research Note: The Speaker model focuses purely on:
        - Reflex generation (fast, character voice)
        - Response synthesis (with psychological context)
        
        This separation allows Speaker to be upgraded to larger models
        without affecting the Retriever.
        """
        samples = []
        
        print(f"Generating {num_samples} speaker samples...")
        for i in range(0, num_samples, batch_size):
            batch_tasks = [
                self.generate_speaker_sample()
                for _ in range(min(batch_size, num_samples - i))
            ]
            batch_samples = await asyncio.gather(*batch_tasks)
            samples.extend([s.to_training_format() for s in batch_samples])
            print(f"  Progress: {len(samples)}/{num_samples}")
        
        random.shuffle(samples)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"Speaker dataset saved to {self.output_path}")
        print(f"Total samples: {len(samples)}")
        
        return self.output_path


# =============================================================================
# SAMPLE GENERATORS (For Testing)
# =============================================================================

def generate_sample_listener() -> dict:
    """Generate a single listener sample for testing."""
    log, scenario = DataGenerator()._generate_log()
    return {
        "input_log": log,
        "expected_output": {
            "impact": "HIGH" if scenario["stress_range"][1] > 70 else "MEDIUM",
            "valence": scenario["valence"],
        }
    }


def generate_sample_speaker() -> dict:
    """Generate a single speaker sample for testing."""
    gen = DataGenerator()
    log, scenario = gen._generate_log()
    state = gen._generate_state(scenario)
    return {
        "input_log": log,
        "state": asdict(state),
    }


# =============================================================================
# CLI
# =============================================================================

async def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate SFT training data for Ego-Tree dual-model architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate legacy combined dataset (mock teacher)
  python training/data_gen.py --output dataset_sft.jsonl
  
  # Generate Retriever-only dataset
  python training/data_gen.py --task retriever --output dataset_retriever.jsonl
  
  # Generate Speaker-only dataset
  python training/data_gen.py --task speaker --output dataset_speaker.jsonl
  
  # Custom language distribution (80% Chinese, 15% English, 5% other)
  python training/data_gen.py --task speaker --lang-zh 80 --lang-en 15 --lang-other 5
  
  # Use OpenAI/DeepSeek API
  python training/data_gen.py --task speaker --provider openai --api-key sk-xxx --model gpt-4o
  
  # Use Gemini API
  python training/data_gen.py --task speaker --provider gemini --api-key AIza... --model gemini-2.0-flash
        """
    )
    parser.add_argument(
        "--task", 
        choices=["all", "retriever", "speaker"], 
        default="all",
        help="Which dataset to generate: 'all' (legacy), 'retriever', or 'speaker'"
    )
    parser.add_argument("--output", help="Output path (auto-generated if not specified)")
    parser.add_argument("--listener-samples", type=int, default=500, help="Listener samples (legacy mode)")
    parser.add_argument("--speaker-samples", type=int, default=500, help="Speaker samples")
    parser.add_argument("--defense-samples", type=int, default=300, help="Defense check samples (retriever)")
    parser.add_argument("--hyde-samples", type=int, default=200, help="HyDE query samples (retriever)")
    parser.add_argument("--batch-size", type=int, default=10)
    
    # Provider configuration
    parser.add_argument(
        "--provider", 
        choices=["mock", "openai", "gemini"], 
        default="mock",
        help="Teacher model provider: 'mock' (testing), 'openai' (GPT-4o/DeepSeek), 'gemini'"
    )
    parser.add_argument("--api-key", default=None, help="API key for teacher model")
    parser.add_argument("--model", default=None, help="Teacher model name (default varies by provider)")
    parser.add_argument("--base-url", default=None, help="Custom API base URL (for OpenAI-compatible APIs)")
    
    # Legacy argument (deprecated, use --provider instead)
    parser.add_argument("--use-openai", action="store_true", help="[Deprecated] Use --provider openai instead")
    
    # Language distribution arguments
    parser.add_argument("--lang-zh", type=float, default=70, 
                        help="Percentage of Chinese samples (default: 70)")
    parser.add_argument("--lang-en", type=float, default=20, 
                        help="Percentage of English samples (default: 20)")
    parser.add_argument("--lang-other", type=float, default=10, 
                        help="Percentage of other languages (ja/fr/ru/ko, default: 10)")
    
    args = parser.parse_args()
    
    # Handle legacy --use-openai flag
    if args.use_openai and args.provider == "mock":
        args.provider = "openai"
        print("[Warning] --use-openai is deprecated, use --provider openai instead")
    
    # Convert percentages to weights and distribute "other" among languages
    total = args.lang_zh + args.lang_en + args.lang_other
    other_per_lang = args.lang_other / 4  # Split among ja, fr, ru, ko
    
    lang_weights = {
        "zh": args.lang_zh / total,
        "en": args.lang_en / total,
        "ja": other_per_lang / total,
        "fr": other_per_lang / total,
        "ru": other_per_lang / total,
        "ko": other_per_lang / total,
    }
    
    print(f"Language distribution: ZH={lang_weights['zh']*100:.1f}%, EN={lang_weights['en']*100:.1f}%, "
          f"Other={args.lang_other/total*100:.1f}% (JA/FR/RU/KO)")
    
    # Auto-generate output path if not specified
    if args.output is None:
        if args.task == "retriever":
            args.output = "training/dataset_retriever.jsonl"
        elif args.task == "speaker":
            args.output = "training/dataset_speaker.jsonl"
        else:
            args.output = "training/dataset_sft.jsonl"
    
    # Initialize teacher model based on provider
    if args.provider == "openai":
        if not args.api_key:
            print("ERROR: --api-key required for OpenAI provider")
            return
        model = args.model or "gpt-4o"
        base_url = args.base_url or "https://api.openai.com/v1"
        teacher = OpenAITeacherLLM(api_key=args.api_key, base_url=base_url, model=model)
        print(f"Using OpenAI provider: {model} @ {base_url}")
        
    elif args.provider == "gemini":
        if not args.api_key:
            print("ERROR: --api-key required for Gemini provider")
            return
        model = args.model or "gemini-2.0-flash"
        teacher = GeminiTeacherLLM(api_key=args.api_key, model=model)
        print(f"Using Gemini provider: {model}")
        
    else:  # mock
        print("Using mock teacher (for testing only)")
        teacher = MockTeacherLLM()
    
    generator = DataGenerator(teacher=teacher, output_path=args.output, lang_weights=lang_weights)
    
    if args.task == "retriever":
        print("=== Generating Retriever Dataset (Dual-Model) ===")
        await generator.generate_retriever_dataset(
            num_defense_samples=args.defense_samples,
            num_hyde_samples=args.hyde_samples,
            batch_size=args.batch_size,
        )
    elif args.task == "speaker":
        print("=== Generating Speaker Dataset (Dual-Model) ===")
        await generator.generate_speaker_dataset(
            num_samples=args.speaker_samples,
            batch_size=args.batch_size,
        )
    else:  # all (legacy)
        print("=== Generating Combined Dataset (Legacy) ===")
        await generator.generate_dataset(
            num_listener_samples=args.listener_samples,
            num_speaker_samples=args.speaker_samples,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    asyncio.run(main())
