"""
Ego Core: Async Dual-Stream Inference Engine.

Research Note: This module implements "Cognitive Decoupling" - the key
innovation for solving latency problems in conversational AI.

Traditional architectures wait for full reasoning before responding, causing:
- 2-5 second dead air
- Unnatural conversation flow
- User frustration

Our approach runs TWO cognitive tracks in parallel:
- System 1 (Reflex): Fast (<500ms), generates fillers to "hold the floor"
- System 2 (Reflection): Slow (2s+), performs deep reasoning

The streams are stitched together, creating the illusion of instantaneous
response while maintaining quality reasoning.

Additionally, System 2 implements "Intent-Driven HyDE Retrieval":
- Instead of searching for what the USER asked...
- We search for what the agent's DEFENSE MECHANISM needs
- This creates psychologically authentic coping responses
"""

from __future__ import annotations
import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import AsyncGenerator, Callable, List, Optional, Protocol, Tuple
from uuid import uuid4

from schema import MemoryTree, DefenseMechanism
from tree_manager import TreeManager
from mem_listener import MemListener, ColdStorageInterface, MockColdStorage
from prompts.inference_prompts import (
    get_mood_from_state,
    get_fallback_filler,
    format_reflex_prompt,
    format_defense_check_prompt,
    format_hyde_prompt,
    format_synthesis_prompt,
)
from prompts.gating_prompts import (
    RouteType,
    format_gatekeeper_prompt,
    format_bridge_prompt,
    format_direct_response_prompt,
    format_router_prompt,
    parse_router_response,
    classify_by_rules,
    classify_by_rules_binary,
    parse_route_type,
)


# =============================================================================
# LLM INTERFACES (DUAL-MODEL ARCHITECTURE)
# =============================================================================

class RetrieverLLMInterface(Protocol):
    """
    Protocol for Retriever LLM backend.
    
    Research Note: The Retriever is responsible for:
    1. Defense mechanism activation checks (structured JSON output)
    2. HyDE query generation (intent-driven hypothetical memories)
    
    This model should be fine-tuned for:
    - Accurate JSON output
    - Understanding psychological defense mechanisms
    - Generating effective search queries
    
    Typically a 7B model is sufficient for this task.
    """
    
    async def check_defense(self, prompt: str, max_tokens: int = 100) -> str:
        """Check if defense mechanism should activate. Returns JSON."""
        ...
    
    async def generate_hyde_queries(self, prompt: str, max_tokens: int = 150) -> str:
        """Generate hypothetical memory queries for retrieval."""
        ...


class SpeakerLLMInterface(Protocol):
    """
    Protocol for Speaker LLM backend.
    
    Research Note: The Speaker is responsible for:
    1. System 1 reflex generation (fast, <500ms)
    2. System 2 response synthesis (with character voice)
    
    This model should be fine-tuned for:
    - Character-specific language style
    - Psychological authenticity in responses
    - Smooth integration with retrieved memories
    
    Can be upgraded to larger models (14B, 72B) for better quality.
    """
    
    async def generate_reflex(self, prompt: str, max_tokens: int = 10) -> str:
        """Fast reflex generation for System 1."""
        ...
    
    async def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        """Full response synthesis for System 2."""
        ...


# Legacy interface for backward compatibility
class AsyncLLMInterface(Protocol):
    """Protocol for async LLM backends (legacy, use RetrieverLLM/SpeakerLLM)."""
    
    async def generate(self, prompt: str, max_tokens: int = 100) -> str:
        """Generate a response asynchronously."""
        ...
    
    async def generate_fast(self, prompt: str, max_tokens: int = 10) -> str:
        """Fast generation for System 1."""
        ...


class MockRetrieverLLM:
    """Mock Retriever LLM for testing."""
    
    def __init__(self, delay: float = 0.3):
        self.delay = delay
    
    async def check_defense(self, prompt: str, max_tokens: int = 100) -> str:
        await asyncio.sleep(self.delay)
        return '{"should_activate": true, "mechanism": "RATIONALIZATION", "intent": "justify the situation"}'
    
    async def generate_hyde_queries(self, prompt: str, max_tokens: int = 150) -> str:
        await asyncio.sleep(self.delay)
        return "1. I remember something similar happening before\n2. There were technical issues that day\n3. Others had the same problem"


class MockSpeakerLLM:
    """Mock Speaker LLM for testing."""
    
    def __init__(self, reflex_delay: float = 0.1, response_delay: float = 0.5):
        self.reflex_delay = reflex_delay
        self.response_delay = response_delay
    
    async def generate_reflex(self, prompt: str, max_tokens: int = 10) -> str:
        await asyncio.sleep(self.reflex_delay)
        return "Hmm..."
    
    async def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        await asyncio.sleep(self.response_delay)
        return "I understand what you're saying. Let me think about that..."


class MockAsyncLLM:
    """Mock async LLM for testing (legacy compatibility wrapper)."""
    
    def __init__(self, system1_delay: float = 0.1, system2_delay: float = 0.5):
        self.system1_delay = system1_delay
        self.system2_delay = system2_delay
        # Wrap both interfaces
        self._retriever = MockRetrieverLLM(delay=system2_delay)
        self._speaker = MockSpeakerLLM(reflex_delay=system1_delay, response_delay=system2_delay)
    
    async def generate(self, prompt: str, max_tokens: int = 100) -> str:
        await asyncio.sleep(self.system2_delay)
        
        prompt_lower = prompt.lower()
        
        # Defense check prompts contain "should_activate" in output format
        if "should_activate" in prompt_lower or "defense" in prompt_lower and "trigger" in prompt_lower:
            return '{"should_activate": true, "mechanism": "RATIONALIZATION", "intent": "justify the situation"}'
        elif "hypothetical" in prompt_lower or "hyde" in prompt_lower or "generate" in prompt_lower and "memories" in prompt_lower:
            return "1. I remember something similar happening before\n2. There were technical issues that day\n3. Others had the same problem"
        else:
            return "I understand what you're saying. Let me think about that..."
    
    async def generate_fast(self, prompt: str, max_tokens: int = 10) -> str:
        await asyncio.sleep(self.system1_delay)
        return "Hmm..."
    
    # Dual-model interface methods
    async def check_defense(self, prompt: str, max_tokens: int = 100) -> str:
        return await self._retriever.check_defense(prompt, max_tokens)
    
    async def generate_hyde_queries(self, prompt: str, max_tokens: int = 150) -> str:
        return await self._retriever.generate_hyde_queries(prompt, max_tokens)
    
    async def generate_reflex(self, prompt: str, max_tokens: int = 10) -> str:
        return await self._speaker.generate_reflex(prompt, max_tokens)
    
    async def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        return await self._speaker.generate_response(prompt, max_tokens)


class TransformersRetrieverLLM:
    """Transformers-based Retriever LLM for HyDE and defense checks."""
    
    def __init__(
        self,
        model_name: str = "unsloth/Qwen3-8B-Instruct-bnb-4bit",
        lora_path: Optional[str] = None,
        use_modelscope: bool = False,
    ):
        import asyncio
        self.model_name = model_name
        self.lora_path = lora_path
        self.use_modelscope = use_modelscope
        self._model = None
        self._tokenizer = None
    
    def _ensure_loaded(self):
        """Lazy load model and tokenizer."""
        if self._model is not None:
            return
        
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            raise ImportError("Install unsloth: pip install unsloth")
        
        print(f"Loading Retriever model: {self.model_name} (ModelScope: {self.use_modelscope})")
        
        # Resolve model path (download if needed)
        from model_utils import get_model_path
        model_path = get_model_path(self.model_name, self.use_modelscope)
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,  # Prevent HuggingFace Hub access
        )
        
        # Load LoRA adapter if specified
        if self.lora_path:
            print(f"Loading LoRA adapter: {self.lora_path}")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.lora_path)
        
        # Set to inference mode
        FastLanguageModel.for_inference(model)
        
        self._model = model
        self._tokenizer = tokenizer
    
    def _generate_sync(self, prompt: str, max_tokens: int) -> str:
        """Synchronous generation (to be wrapped in async)."""
        self._ensure_loaded()
        
        # Use chat template for Qwen3 models with thinking disabled
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,  # Disable thinking mode for direct responses
        ).to(self._model.device)
        
        outputs = self._model.generate(
            input_ids=inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
        )
        
        # Decode only the newly generated tokens (exclude input)
        response = self._tokenizer.decode(
            outputs[0][inputs.shape[1]:], 
            skip_special_tokens=True
        ).strip()
        
        return response
    
    async def check_defense(self, prompt: str, max_tokens: int = 100) -> str:
        """Check defense mechanism activation."""
        import asyncio
        # Run in thread pool to avoid blocking event loop
        return await asyncio.to_thread(self._generate_sync, prompt, max_tokens)
    
    async def generate_hyde_queries(self, prompt: str, max_tokens: int = 150) -> str:
        """Generate HyDE queries."""
        import asyncio
        return await asyncio.to_thread(self._generate_sync, prompt, max_tokens)


class TransformersSpeakerLLM:
    """Transformers-based Speaker LLM for reflex and response generation."""
    
    def __init__(
        self,
        reflex_model: str = "unsloth/Qwen3-0.6B-Instruct-bnb-4bit",
        response_model: str = "unsloth/Qwen3-8B-Instruct-bnb-4bit",
        lora_path: Optional[str] = None,
        use_modelscope: bool = False,
    ):
        self.reflex_model_name = reflex_model
        self.response_model_name = response_model
        self.lora_path = lora_path
        self.use_modelscope = use_modelscope
        
        self._reflex_model = None
        self._reflex_tokenizer = None
        self._response_model = None
        self._response_tokenizer = None
    
    def _ensure_reflex_loaded(self):
        """Lazy load reflex model."""
        if self._reflex_model is not None:
            return
        
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            raise ImportError("Install unsloth: pip install unsloth")
        
        print(f"Loading Reflex model: {self.reflex_model_name} (ModelScope: {self.use_modelscope})")
        
        from model_utils import get_model_path
        model_path = get_model_path(self.reflex_model_name, self.use_modelscope)
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=512,  # Reflex is short
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,  # Prevent HuggingFace Hub access
        )
        
        FastLanguageModel.for_inference(model)
        
        self._reflex_model = model
        self._reflex_tokenizer = tokenizer
    
    def _ensure_response_loaded(self):
        """Lazy load response model."""
        if self._response_model is not None:
            return
        
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            raise ImportError("Install unsloth: pip install unsloth")
        
        print(f"Loading Response model: {self.response_model_name} (ModelScope: {self.use_modelscope})")
        
        from model_utils import get_model_path
        model_path = get_model_path(self.response_model_name, self.use_modelscope)
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,  # Prevent HuggingFace Hub access
        )
        
        # Load LoRA adapter if specified
        if self.lora_path:
            print(f"Loading LoRA adapter: {self.lora_path}")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.lora_path)
        
        FastLanguageModel.for_inference(model)
        
        self._response_model = model
        self._response_tokenizer = tokenizer
    
    def _generate_sync(self, model, tokenizer, prompt: str, max_tokens: int) -> str:
        """Synchronous generation."""
        # Use chat template for Qwen3 models with thinking disabled
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,  # Disable thinking mode for direct responses
        ).to(model.device)
        
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
        )
        
        # Decode only the newly generated tokens (exclude input)
        response = tokenizer.decode(
            outputs[0][inputs.shape[1]:], 
            skip_special_tokens=True
        ).strip()
        
        return response
    
    async def generate_reflex(self, prompt: str, max_tokens: int = 10) -> str:
        """Generate fast reflex response."""
        import asyncio
        self._ensure_reflex_loaded()
        return await asyncio.to_thread(
            self._generate_sync, 
            self._reflex_model, 
            self._reflex_tokenizer, 
            prompt, 
            max_tokens
        )
    
    async def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate full response."""
        import asyncio
        self._ensure_response_loaded()
        return await asyncio.to_thread(
            self._generate_sync, 
            self._response_model, 
            self._response_tokenizer, 
            prompt, 
            max_tokens
        )


# =============================================================================
# VECTOR SEARCH INTERFACE
# =============================================================================

class VectorSearchInterface(Protocol):
    """Protocol for vector similarity search."""
    
    async def search(self, query: str, top_k: int = 3) -> List[str]:
        """Search for similar memories."""
        ...


class MockVectorSearch:
    """Mock vector search for testing."""
    
    def __init__(self, cold_storage: Optional[ColdStorageInterface] = None):
        self.cold_storage = cold_storage or MockColdStorage()
    
    async def search(self, query: str, top_k: int = 3) -> List[str]:
        await asyncio.sleep(0.1)  # Simulate search latency
        # In production, this would do actual vector search
        return [f"Retrieved memory for: {query[:50]}..."]


# =============================================================================
# RESPONSE DATACLASS
# =============================================================================

@dataclass
class DualStreamResponse:
    """
    Complete response from dual-stream inference.
    
    Research Note: This captures the full cognitive process:
    - reflex: The immediate filler
    - reflection: The deep reasoning result
    - defense_used: Which defense mechanism (if any) was active
    - retrieved_memories: Evidence gathered for the defense
    - latencies: Timing data for performance analysis
    """
    reflex: str
    reflection: str
    defense_used: Optional[str] = None
    defense_intent: Optional[str] = None
    retrieved_memories: List[str] = None
    system1_latency_ms: float = 0.0
    system2_latency_ms: float = 0.0
    
    def __post_init__(self):
        if self.retrieved_memories is None:
            self.retrieved_memories = []
    
    def stitched_response(self) -> str:
        """Get the final stitched response."""
        if self.reflection:
            return f"{self.reflex} {self.reflection}"
        return self.reflex
    
    def to_dict(self) -> dict:
        return {
            "reflex": self.reflex,
            "reflection": self.reflection,
            "defense_used": self.defense_used,
            "defense_intent": self.defense_intent,
            "retrieved_memories": self.retrieved_memories,
            "system1_latency_ms": self.system1_latency_ms,
            "system2_latency_ms": self.system2_latency_ms,
            "full_response": self.stitched_response(),
        }


# =============================================================================
# EGO CORE
# =============================================================================

class EgoCore:
    """
    The brain that speaks: Async dual-stream inference engine.
    
    Research Note: EgoCore is the central orchestrator for response generation.
    It manages the parallel execution of System 1 (reflex) and System 2 
    (reflection), ensuring low-latency response while maintaining quality.
    
    The key innovation is "Intent-Driven HyDE Retrieval": when a defense
    mechanism is active, we don't search for what the user asked, but for
    what the agent's psychology NEEDS to cope with the situation.
    """
    
    def __init__(
        self,
        tree_manager: TreeManager,
        llm: Optional[AsyncLLMInterface] = None,
        retriever_llm: Optional[RetrieverLLMInterface] = None,
        speaker_llm: Optional[SpeakerLLMInterface] = None,
        vector_search: Optional[VectorSearchInterface] = None,
        defense_stress_threshold: float = 60.0,
        enable_hyde: bool = True,
    ):
        """
        Initialize EgoCore.
        
        Args:
            tree_manager: The TreeManager containing agent state
            llm: Legacy unified LLM backend (deprecated, use retriever_llm/speaker_llm)
            retriever_llm: LLM for HyDE query generation and defense checks
            speaker_llm: LLM for reflex and response synthesis
            vector_search: Vector search for cold storage retrieval
            defense_stress_threshold: Stress level to trigger defense checks
            enable_hyde: Whether to use Intent-Driven HyDE retrieval
        
        Note:
            If retriever_llm and speaker_llm are not provided, falls back to llm.
            If llm is also not provided, uses MockAsyncLLM which implements both.
        """
        self.tree_manager = tree_manager
        
        # Dual-model architecture: separate retriever and speaker
        # Fall back to unified llm if specific models not provided
        default_llm = llm or MockAsyncLLM()
        self.retriever_llm = retriever_llm or default_llm
        self.speaker_llm = speaker_llm or default_llm
        
        # Legacy compatibility
        self.llm = default_llm
        
        self.vector_search = vector_search or MockVectorSearch()
        self.defense_stress_threshold = defense_stress_threshold
        self.enable_hyde = enable_hyde
        
        # Performance tracking
        self._last_response: Optional[DualStreamResponse] = None
    
    # =========================================================================
    # MAIN GENERATION PIPELINE
    # =========================================================================
    
    async def generate_response(
        self, 
        user_message: str
    ) -> AsyncGenerator[str, None]:
        """
        Generate a response using dual-stream inference.
        
        Research Note: This is the main entry point. It:
        1. Launches System 1 and System 2 in parallel
        2. Yields System 1 result immediately (for TTS streaming)
        3. Yields System 2 result when ready
        
        The async generator pattern allows the caller to stream output
        to TTS as soon as each part is ready.
        
        Args:
            user_message: The user's input
            
        Yields:
            First: System 1 reflex (filler)
            Second: System 2 reflection (full response)
        """
        # Launch both tracks in parallel
        system1_task = asyncio.create_task(
            self._system1_reflex(user_message)
        )
        system2_task = asyncio.create_task(
            self._system2_reflect(user_message, system1_task)
        )
        
        # Wait for and yield System 1 (fast path)
        reflex, s1_latency = await system1_task
        yield reflex
        
        # Wait for and yield System 2 (slow path)
        reflection, defense, intent, memories, s2_latency = await system2_task
        yield reflection
        
        # Store complete response for debugging
        self._last_response = DualStreamResponse(
            reflex=reflex,
            reflection=reflection,
            defense_used=defense,
            defense_intent=intent,
            retrieved_memories=memories,
            system1_latency_ms=s1_latency,
            system2_latency_ms=s2_latency,
        )
    
    async def generate_response_sync(
        self, 
        user_message: str
    ) -> DualStreamResponse:
        """
        Synchronous wrapper that returns complete response.
        
        Collects all yields from generate_response into a single object.
        """
        parts = []
        async for part in self.generate_response(user_message):
            parts.append(part)
        
        return self._last_response
    
    # =========================================================================
    # SYSTEM 1: REFLEX (FAST PATH)
    # =========================================================================
    
    async def _system1_reflex(
        self, 
        user_message: str
    ) -> Tuple[str, float]:
        """
        Generate immediate reflex response (<500ms target).
        
        Research Note: System 1 is intentionally minimal:
        - Only uses current mood and stress
        - Generates 1-5 word fillers
        - Uses the fast/small model
        
        If the LLM is too slow, we have pre-computed fallback fillers.
        
        Args:
            user_message: The user's input
            
        Returns:
            Tuple of (reflex_response, latency_ms)
        """
        start_time = time.perf_counter()
        
        # Get current psychological state
        psyche = self.tree_manager.tree.psyche
        current = psyche.current
        big_five = current.current_big_five.to_dict()
        
        mood = get_mood_from_state(
            stress=current.stress_meter,
            sanity=current.sanity,
            neuroticism=big_five["N"],
        )
        
        try:
            # Try LLM generation with timeout
            prompt = format_reflex_prompt(
                agent_name=self.tree_manager.tree.agent_name,
                mood=mood,
                stress=current.stress_meter,
                message=user_message,
            )
            
            # Use Speaker LLM's fast reflex generation with aggressive timeout
            reflex = await asyncio.wait_for(
                self.speaker_llm.generate_reflex(prompt, max_tokens=10),
                timeout=0.4  # 400ms timeout to stay under 500ms total
            )
            
            # Clean up response
            reflex = reflex.strip().strip('"').strip()
            if not reflex:
                reflex = get_fallback_filler(mood)
                
        except asyncio.TimeoutError:
            # Fallback to pre-computed filler
            reflex = get_fallback_filler(mood)
        except Exception:
            reflex = get_fallback_filler(mood)
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        return reflex, latency_ms
    
    # =========================================================================
    # SYSTEM 2: REFLECTION (SLOW PATH)
    # =========================================================================
    
    async def _system2_reflect(
        self,
        user_message: str,
        system1_task: asyncio.Task,
    ) -> Tuple[str, Optional[str], Optional[str], List[str], float]:
        """
        Generate deep reflection response (2s+ expected).
        
        Research Note: System 2 is the "slow thinking" path. It:
        1. Checks if defense mechanisms should activate
        2. If so, uses Intent-Driven HyDE to find supporting memories
        3. Synthesizes a complete response with full context
        
        The system1_task is passed in so we can get the reflex result
        for smooth stitching.
        
        Args:
            user_message: The user's input
            system1_task: The System 1 task (to get reflex for stitching)
            
        Returns:
            Tuple of (reflection, defense_used, intent, memories, latency_ms)
        """
        start_time = time.perf_counter()
        
        # Get current psychological state
        psyche = self.tree_manager.tree.psyche
        current = psyche.current
        big_five = current.current_big_five.to_dict()
        
        mood = get_mood_from_state(
            stress=current.stress_meter,
            sanity=current.sanity,
            neuroticism=big_five["N"],
        )
        
        # Get active defenses from schema
        active_defenses = [d.value for d in psyche.get_active_defenses()]
        
        # Step 1: Check if we should activate a defense mechanism
        defense_used = None
        defense_intent = None
        retrieved_memories = []
        
        if current.stress_meter >= self.defense_stress_threshold:
            defense_result = await self._check_defense_activation(
                user_message, active_defenses
            )
            if defense_result:
                defense_used, defense_intent = defense_result
                
                # Step 2: Intent-Driven HyDE retrieval
                if self.enable_hyde and defense_intent:
                    retrieved_memories = await self._hyde_retrieval(
                        defense_used, defense_intent
                    )
        
        # Wait for System 1 to complete (should already be done)
        reflex, _ = await system1_task
        
        # Step 3: Synthesize full response
        recent_events = self._get_recent_events_text()
        agenda_context = self.tree_manager.tree.agenda.to_prompt_section() or "No current agenda."
        
        prompt = format_synthesis_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            stress=current.stress_meter,
            mood=mood,
            big_five=big_five,
            defense_mechanism=defense_used,
            intent=defense_intent,
            retrieved_memories="\n".join(retrieved_memories) if retrieved_memories else None,
            recent_events=recent_events,
            user_message=user_message,
            reflex_response=reflex,
            agenda_context=agenda_context,
        )
        
        # Use Speaker LLM for response synthesis
        reflection = await self.speaker_llm.generate_response(prompt, max_tokens=150)
        reflection = reflection.strip()
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        return reflection, defense_used, defense_intent, retrieved_memories, latency_ms
    
    # =========================================================================
    # DEFENSE MECHANISM HANDLING
    # =========================================================================
    
    async def _check_defense_activation(
        self,
        trigger_event: str,
        active_defenses: List[str],
    ) -> Optional[Tuple[str, str]]:
        """
        Check if a defense mechanism should activate.
        
        Research Note: The LLM decides IF a defense activates and WHAT
        the intent is. This intent drives the HyDE retrieval.
        
        Returns:
            Tuple of (mechanism, intent) or None if no defense activates
        """
        psyche = self.tree_manager.tree.psyche
        
        prompt = format_defense_check_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            stress=psyche.current.stress_meter,
            sanity=psyche.current.sanity,
            active_defenses=active_defenses,
            event=trigger_event,
        )
        
        # Use Retriever LLM for defense mechanism checks
        response = await self.retriever_llm.check_defense(prompt, max_tokens=100)
        
        # Parse JSON response
        try:
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if data.get("should_activate") and data.get("mechanism"):
                    return (data["mechanism"], data.get("intent", "cope"))
        except (json.JSONDecodeError, KeyError):
            pass
        
        return None
    
    async def _hyde_retrieval(
        self,
        defense_mechanism: str,
        intent: str,
    ) -> List[str]:
        """
        Intent-Driven HyDE (Hypothetical Document Embeddings) retrieval.
        
        Research Note: This is THE INNOVATION. Traditional RAG searches
        for what the user asked. We search for what the agent's PSYCHOLOGY
        needs to cope with the situation.
        
        Process:
        1. Generate hypothetical memories that would support the defense
        2. Use these as queries for vector search
        3. Retrieve actual memories that match
        
        This creates psychologically authentic responses where the agent
        "remembers" evidence that supports its coping mechanism.
        
        Args:
            defense_mechanism: The active defense (e.g., "RATIONALIZATION")
            intent: What the agent wants to prove (e.g., "justify why I lost")
            
        Returns:
            List of retrieved memory strings
        """
        # Step 1: Generate hypothetical memories
        prompt = format_hyde_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            defense_mechanism=defense_mechanism,
            intent=intent,
        )
        
        # Use Retriever LLM for HyDE query generation
        hyde_response = await self.retriever_llm.generate_hyde_queries(prompt, max_tokens=150)
        
        # Parse into individual queries
        hypothetical_memories = []
        for line in hyde_response.split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                # Remove numbering/bullets
                clean = re.sub(r'^[\d\.\-\*]+\s*', '', line)
                if clean:
                    hypothetical_memories.append(clean)
        
        if not hypothetical_memories:
            return []
        
        # Step 2: Use hypothetical memories as search queries
        all_retrieved = []
        for query in hypothetical_memories[:3]:  # Limit to 3 queries
            results = await self.vector_search.search(query, top_k=2)
            all_retrieved.extend(results)
        
        # Deduplicate
        return list(set(all_retrieved))
    
    # =========================================================================
    # HELPERS
    # =========================================================================
    
    def _get_recent_events_text(self, count: int = 5) -> str:
        """Get recent events as text for context."""
        events = self.tree_manager.tree.get_recent_events(count=count)
        if not events:
            return "No recent events."
        
        lines = []
        for event in events:
            lines.append(event.to_prompt_line())
        return "\n".join(lines)
    
    def get_last_response(self) -> Optional[DualStreamResponse]:
        """Get the last complete response for debugging."""
        return self._last_response
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics."""
        if not self._last_response:
            return {"error": "No response generated yet"}
        
        return {
            "system1_latency_ms": self._last_response.system1_latency_ms,
            "system2_latency_ms": self._last_response.system2_latency_ms,
            "system1_under_500ms": self._last_response.system1_latency_ms < 500,
            "defense_activated": self._last_response.defense_used is not None,
            "memories_retrieved": len(self._last_response.retrieved_memories),
        }


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_ego_core(
    tree_manager: TreeManager,
    use_ollama: bool = False,
    ollama_base_url: str = "http://localhost:11434",
    fast_model: str = "qwen3:0.6b",
    smart_model: str = "qwen3:8b",
) -> EgoCore:
    """
    Create an EgoCore instance (DEPRECATED - use create_ego_core_from_config instead).
    
    This function is kept for backward compatibility but now always uses MockAsyncLLM.
    For real model inference, use create_ego_core_from_config() with a DualModelConfig.
    
    Args:
        tree_manager: The TreeManager for this agent
        use_ollama: Ignored (deprecated)
        ollama_base_url: Ignored (deprecated)
        fast_model: Ignored (deprecated)
        smart_model: Ignored (deprecated)
        
    Returns:
        Configured EgoCore instance with mock LLMs
    """
    import warnings
    warnings.warn(
        "create_ego_core() is deprecated. Use create_ego_core_from_config() instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Always use mock for legacy interface
    llm = MockAsyncLLM()
    
    return EgoCore(
        tree_manager=tree_manager,
        llm=llm,
        vector_search=MockVectorSearch(),
    )



def create_ego_core_dual_model(
    tree_manager: TreeManager,
    retriever_model: str = "qwen3:8b",
    speaker_model: str = "qwen3:8b",
    reflex_model: str = "qwen3:0.6b",
    retriever_base_url: str = "http://localhost:11434",
    speaker_base_url: str = "http://localhost:11434",
    use_mock: bool = False,
) -> EgoCore:
    """
    Create an EgoCore instance with dual-model architecture (DEPRECATED).
    
    This function is deprecated. Use create_ego_core_from_config() instead for real models.
    
    Args:
        tree_manager: The TreeManager for this agent
        retriever_model: Ignored (deprecated)
        speaker_model: Ignored (deprecated)
        reflex_model: Ignored (deprecated)
        retriever_base_url: Ignored (deprecated)
        speaker_base_url: Ignored (deprecated)
        use_mock: Ignored (always uses mock)
        
    Returns:
        Configured EgoCore instance with mock LLMs
    """
    import warnings
    warnings.warn(
        "create_ego_core_dual_model() is deprecated. Use create_ego_core_from_config() instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Always use mock
    retriever_llm = MockRetrieverLLM()
    speaker_llm = MockSpeakerLLM()
    
    return EgoCore(
        tree_manager=tree_manager,
        retriever_llm=retriever_llm,
        speaker_llm=speaker_llm,
        vector_search=MockVectorSearch(),
    )



def create_ego_core_from_config(
    tree_manager: TreeManager,
    config: Optional["DualModelConfig"] = None,
    use_modelscope: bool = False,
) -> EgoCore:
    """
    Create an EgoCore instance from a DualModelConfig.
    
    Args:
        tree_manager: The TreeManager for this agent
        config: Optional DualModelConfig, uses default if not provided
        use_modelscope: If True, download models from ModelScope (China mirror)
        
    Returns:
        Configured EgoCore instance
        
    Example:
        from model_config import DualModelConfig
        
        # Use environment variables
        config = DualModelConfig.from_env()
        core = create_ego_core_from_config(tree_manager, config)
        
        # Use upgraded speaker
        config = DualModelConfig.with_large_speaker("qwen3:72b")
        core = create_ego_core_from_config(tree_manager, config)
        
        # Use ModelScope (China)
        core = create_ego_core_from_config(tree_manager, config, use_modelscope=True)
    """
    # Import here to avoid circular dependency
    try:
        from model_config import DualModelConfig, DEFAULT_CONFIG
        if config is None:
            config = DEFAULT_CONFIG
    except ImportError:
        # Fallback if model_config not available
        return create_ego_core(tree_manager, use_ollama=False)
    
    retriever_llm = TransformersRetrieverLLM(
        model_name=config.retriever_model.model_name,
        lora_path=config.retriever_lora_path or config.retriever_model.lora_path,
        use_modelscope=use_modelscope,
    )
    speaker_llm = TransformersSpeakerLLM(
        reflex_model=config.reflex_model.model_name,
        response_model=config.speaker_model.model_name,
        lora_path=config.speaker_lora_path or config.speaker_model.lora_path,
        use_modelscope=use_modelscope,
    )
    
    return EgoCore(
        tree_manager=tree_manager,
        retriever_llm=retriever_llm,
        speaker_llm=speaker_llm,
        vector_search=MockVectorSearch(),
    )


# =============================================================================
# GATEKEEPER INTERFACE (ADAPTIVE ROUTING)
# =============================================================================

class GatekeeperInterface(Protocol):
    """Protocol for input classification gatekeeper.
    
    Research Note: The Gatekeeper is a tiny model (<1B) that classifies
    user input into routing categories within ~50ms. This enables intelligent
    routing that avoids the heavy pipeline for simple interactions.
    """
    
    async def classify(self, prompt: str, max_tokens: int = 10) -> str:
        """Classify user input. Returns SIMPLE/MEMORY/COMPLEX."""
        ...


class MockGatekeeper:
    """Mock Gatekeeper using rule-based classification.
    
    Research Note: This provides a zero-latency fallback when no LLM
    gatekeeper is available. It uses pattern matching and heuristics.
    """
    
    def __init__(self, delay: float = 0.01):
        self.delay = delay
    
    async def classify(self, prompt: str, max_tokens: int = 10) -> str:
        await asyncio.sleep(self.delay)
        # Use rule-based classification
        route_type = classify_by_rules(prompt)
        return route_type.value


class TransformersGatekeeper:
    """Transformers-based Gatekeeper using a tiny model.
    
    Research Note: Uses a 0.5B-0.6B model for ultra-fast classification.
    Target latency: <50ms.
    """
    
    def __init__(
        self,
        model_name: str = "unsloth/Qwen3-0.6B-Instruct-bnb-4bit",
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
        except ImportError:
            raise ImportError("Install unsloth: pip install unsloth")
        
        print(f"Loading Gatekeeper model: {self.model_name} (ModelScope: {self.use_modelscope})")
        
        # Resolve model path (download if needed)
        from model_utils import get_model_path
        model_path = get_model_path(self.model_name, self.use_modelscope)
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=256,  # Very short context for classification
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,  # Prevent HuggingFace Hub access
        )
        
        FastLanguageModel.for_inference(model)
        
        self._model = model
        self._tokenizer = tokenizer
    
    def _generate_sync(self, prompt: str, max_tokens: int) -> str:
        """Synchronous generation."""
        self._ensure_loaded()
        
        # Use chat template for Qwen3 models with thinking disabled
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,  # Disable thinking mode for direct responses
        ).to(self._model.device)
        
        outputs = self._model.generate(
            input_ids=inputs,
            max_new_tokens=max_tokens,
            do_sample=False,  # Greedy for consistency
            use_cache=True,
        )
        
        # Decode only the newly generated tokens (exclude input)
        response = self._tokenizer.decode(
            outputs[0][inputs.shape[1]:], 
            skip_special_tokens=True
        ).strip()
        
        return response
    
    async def classify(self, prompt: str, max_tokens: int = 10) -> str:
        """Classify user input."""
        import asyncio
        return await asyncio.to_thread(self._generate_sync, prompt, max_tokens)


# =============================================================================
# COGNITIVE ROUTER (v4 Adaptive Gated Architecture)
# =============================================================================

class CognitiveRouter:
    """Cognitive Pacing Router - System 1 vs System 2 Decision.
    
    Research Note: This class implements the "Gatekeeper" for v4 Adaptive
    Gated Architecture. It mimics the brain's decision to use automatic
    (System 1) vs deliberate (System 2) processing.
    
    Key innovation: Uses a 2-turn context window for smarter classification.
    Simple greetings go to Fast Lane (no filler), while memory/complex
    queries go to Deep Lane (with filler for latency masking).
    
    For NeurIPS: The Router is analogous to Kahneman's System 1/2 model,
    providing "cognitive pacing" that makes the agent feel more human.
    """
    
    def __init__(
        self,
        gatekeeper: Optional[GatekeeperInterface] = None,
        use_rules: bool = False,
    ):
        """Initialize CognitiveRouter.
        
        Args:
            gatekeeper: LLM backend for classification
            use_rules: Force rule-based classification (skip LLM)
        """
        self.gatekeeper = gatekeeper or MockGatekeeper()
        self.use_rules = use_rules
        self._context_buffer: List[dict] = []  # Last 2 turns (4 messages)
    
    def add_context(self, role: str, content: str) -> None:
        """Add a dialogue turn to the context buffer.
        
        Args:
            role: "user" or "assistant"
            content: Message content
        """
        self._context_buffer.append({"role": role, "content": content})
        # Keep only last 4 messages (2 turns)
        while len(self._context_buffer) > 4:
            self._context_buffer.pop(0)
    
    def clear_context(self) -> None:
        """Clear the context buffer."""
        self._context_buffer.clear()
    
    def _format_context(self) -> str:
        """Format context buffer as string for prompt."""
        if not self._context_buffer:
            return ""
        lines = []
        for msg in self._context_buffer:
            role = msg["role"].capitalize()
            content = msg["content"][:100]  # Truncate long messages
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
    
    async def classify(self, message: str) -> str:
        """Classify user input into DIRECT or REFLECTIVE.
        
        Args:
            message: User's input message
            
        Returns:
            "DIRECT" for Fast Lane, "REFLECTIVE" for Deep Lane
        """
        if self.use_rules:
            return self._classify_by_rules(message)
        
        context = self._format_context()
        prompt = format_router_prompt(message, context)
        
        try:
            # Classify with aggressive timeout (1000ms for RTX 4060)
            raw_response = await asyncio.wait_for(
                self.gatekeeper.classify(prompt, max_tokens=20),
                timeout=1.0
            )
            return parse_router_response(raw_response)
        except asyncio.TimeoutError:
            # Fallback to rule-based classification
            return self._classify_by_rules(message)
        except Exception:
            # Conservative fallback
            return self._classify_by_rules(message)
    
    def _classify_by_rules(self, message: str) -> str:
        """Rule-based classification fallback."""
        return classify_by_rules_binary(message)


# =============================================================================
# ADAPTIVE STREAM RESPONSE
# =============================================================================

@dataclass
class AdaptiveStreamResponse:
    """Complete response from adaptive multi-path inference.
    
    Research Note: This extends DualStreamResponse with routing information.
    - route_type: Which path was taken (SIMPLE/MEMORY/COMPLEX)
    - bridge: The suspension phrase (only for Deep Lane)
    - response: The main response content
    """
    route_type: str
    response: str
    bridge: Optional[str] = None
    defense_used: Optional[str] = None
    defense_intent: Optional[str] = None
    retrieved_memories: List[str] = None
    gatekeeper_latency_ms: float = 0.0
    bridge_latency_ms: float = 0.0
    brain_latency_ms: float = 0.0
    
    def __post_init__(self):
        if self.retrieved_memories is None:
            self.retrieved_memories = []
    
    def full_response(self) -> str:
        """Get the complete stitched response."""
        if self.bridge:
            return f"{self.bridge} {self.response}"
        return self.response
    
    def to_dict(self) -> dict:
        return {
            "route_type": self.route_type,
            "response": self.response,
            "bridge": self.bridge,
            "full_response": self.full_response(),
            "defense_used": self.defense_used,
            "defense_intent": self.defense_intent,
            "retrieved_memories": self.retrieved_memories,
            "latency_ms": {
                "gatekeeper": self.gatekeeper_latency_ms,
                "bridge": self.bridge_latency_ms,
                "brain": self.brain_latency_ms,
                "total": self.gatekeeper_latency_ms + max(self.bridge_latency_ms, self.brain_latency_ms),
            },
        }


# =============================================================================
# ADAPTIVE EGO CORE
# =============================================================================

class AdaptiveEgoCore:
    """Gated, Multi-Path Inference Engine.
    
    Research Note: This is the evolution of EgoCore that implements adaptive
    routing based on input complexity:
    
    1. GATEKEEPER STAGE: Classify input (~50ms)
       - Uses tiny model or rule-based fallback
       
    2. ROUTING DECISION:
       - SIMPLE → Fast Lane (direct response, ~500ms, NO filler)
       - MEMORY/COMPLEX → Deep Lane (dual-stream, ~2s, with bridge filler)
       
    3. RESPONSE GENERATION:
       - Fast Lane: Direct call to main model with Persona prompt
       - Deep Lane: Bridge (filler) + Brain (HyDE + synthesis)
    
    This avoids the awkward "Hmm..." for simple greetings while preserving
    latency masking for complex queries.
    """
    
    def __init__(
        self,
        tree_manager: TreeManager,
        gatekeeper: Optional[GatekeeperInterface] = None,
        router: Optional[CognitiveRouter] = None,
        speaker_llm: Optional[SpeakerLLMInterface] = None,
        retriever_llm: Optional[RetrieverLLMInterface] = None,
        vector_search: Optional[VectorSearchInterface] = None,
        defense_stress_threshold: float = 60.0,
        enable_hyde: bool = True,
        use_rule_based_gating: bool = False,
        use_v4_routing: bool = True,
    ):
        """
        Initialize AdaptiveEgoCore.
        
        Args:
            tree_manager: The TreeManager containing agent state
            gatekeeper: Gatekeeper for input classification (v3 legacy)
            router: CognitiveRouter for v4 binary routing
            speaker_llm: LLM for bridge and response generation
            retriever_llm: LLM for HyDE query generation and defense checks
            vector_search: Vector search for cold storage retrieval
            defense_stress_threshold: Stress level to trigger defense checks
            enable_hyde: Whether to use Intent-Driven HyDE retrieval
            use_rule_based_gating: Force rule-based classification (skip LLM)
            use_v4_routing: Use v4 binary DIRECT/REFLECTIVE routing
        """
        self.tree_manager = tree_manager
        self.gatekeeper = gatekeeper or MockGatekeeper()
        self.speaker_llm = speaker_llm or MockSpeakerLLM()
        self.retriever_llm = retriever_llm or MockRetrieverLLM()
        self.vector_search = vector_search or MockVectorSearch()
        self.defense_stress_threshold = defense_stress_threshold
        self.enable_hyde = enable_hyde
        self.use_rule_based_gating = use_rule_based_gating
        self.use_v4_routing = use_v4_routing
        
        # v4: CognitiveRouter for binary DIRECT/REFLECTIVE routing
        self.router = router or CognitiveRouter(
            gatekeeper=self.gatekeeper,
            use_rules=use_rule_based_gating,
        )
        
        # Performance tracking
        self._last_response: Optional[AdaptiveStreamResponse] = None
    
    # =========================================================================
    # MAIN GENERATION PIPELINE
    # =========================================================================
    
    async def generate_response(
        self, 
        user_message: str
    ) -> AsyncGenerator[str, None]:
        """
        Generate a response using adaptive multi-path inference.
        
        Research Note: This is the main entry point for v4 Adaptive Gated
        Architecture. It:
        1. Routes input via CognitiveRouter (DIRECT vs REFLECTIVE)
        2. DIRECT → Fast Lane (no filler, direct response)
        3. REFLECTIVE → Deep Lane (bridge filler + full pipeline)
        
        Args:
            user_message: The user's input
            
        Yields:
            For DIRECT: Single response chunk (no filler!)
            For REFLECTIVE: Bridge chunk, then response chunk
        """
        start_time = time.perf_counter()
        
        # Stage 1: Route via CognitiveRouter (v4) or Gatekeeper (v3 legacy)
        if self.use_v4_routing:
            # v4: Binary DIRECT/REFLECTIVE routing
            route = await self.router.classify(user_message)
            gatekeeper_latency = (time.perf_counter() - start_time) * 1000
            
            if route == "DIRECT":
                # === Path A: Fast Lane ===
                # Read Ego-Tree (Mood/Persona), skip HyDE/Defense/Filler
                response = await self._fast_lane_response(user_message)
                yield response
                
                # Update context buffer for future routing decisions
                self.router.add_context("user", user_message)
                self.router.add_context("assistant", response)
                
                self._last_response = AdaptiveStreamResponse(
                    route_type="DIRECT",
                    response=response,
                    bridge=None,
                    gatekeeper_latency_ms=gatekeeper_latency,
                    brain_latency_ms=(time.perf_counter() - start_time) * 1000 - gatekeeper_latency,
                )
            else:
                # === Path B: Deep Lane (existing v3 logic) ===
                # Trigger bridge filler + full psychological pipeline
                async for chunk in self._deep_lane_response(user_message, RouteType.COMPLEX, gatekeeper_latency):
                    yield chunk
                
                # Update context buffer
                self.router.add_context("user", user_message)
                if self._last_response:
                    self.router.add_context("assistant", self._last_response.response)
        else:
            # v3 Legacy: 3-way SIMPLE/MEMORY/COMPLEX routing
            route_type = await self._classify_input(user_message)
            gatekeeper_latency = (time.perf_counter() - start_time) * 1000
            
            if route_type == RouteType.SIMPLE:
                response = await self._fast_lane_response(user_message)
                yield response
                
                self._last_response = AdaptiveStreamResponse(
                    route_type=route_type.value,
                    response=response,
                    bridge=None,
                    gatekeeper_latency_ms=gatekeeper_latency,
                    brain_latency_ms=(time.perf_counter() - start_time) * 1000 - gatekeeper_latency,
                )
            else:
                async for chunk in self._deep_lane_response(user_message, route_type, gatekeeper_latency):
                    yield chunk
    
    async def generate_response_sync(
        self, 
        user_message: str
    ) -> AdaptiveStreamResponse:
        """
        Synchronous wrapper that returns complete response.
        """
        parts = []
        async for part in self.generate_response(user_message):
            parts.append(part)
        
        return self._last_response
    
    # =========================================================================
    # STAGE 1: GATEKEEPER
    # =========================================================================
    
    async def _classify_input(self, user_message: str) -> RouteType:
        """
        Classify user input into routing category.
        
        Research Note: The Gatekeeper decides whether we need the full
        dual-stream pipeline or can respond directly. This saves significant
        compute for simple interactions.
        """
        if self.use_rule_based_gating:
            # Fast path: rule-based classification
            return classify_by_rules(user_message)
        
        try:
            # Get context for smarter classification
            psyche = self.tree_manager.tree.psyche
            prompt = format_gatekeeper_prompt(
                message=user_message,
                context_summary=None,  # Could add recent events summary
                stress=psyche.current.stress_meter,
            )
            
            # Classify with timeout
            raw_response = await asyncio.wait_for(
                self.gatekeeper.classify(prompt, max_tokens=10),
                timeout=0.1  # 100ms timeout for gatekeeper
            )
            
            return parse_route_type(raw_response)
            
        except asyncio.TimeoutError:
            # Fallback to rule-based
            return classify_by_rules(user_message)
        except Exception:
            # Conservative fallback
            return classify_by_rules(user_message)
    
    # =========================================================================
    # PATH A: FAST LANE (SIMPLE INPUTS)
    # =========================================================================
    
    async def _fast_lane_response(self, user_message: str) -> str:
        """
        Generate a direct response without bridge/filler.
        
        Research Note: For simple inputs (greetings, reactions), we skip
        the dual-stream architecture entirely. The main model is fast enough
        for short responses (~500ms), and fillers would seem awkward.
        """
        psyche = self.tree_manager.tree.psyche
        current = psyche.current
        big_five = current.current_big_five.to_dict()
        
        mood = get_mood_from_state(
            stress=current.stress_meter,
            sanity=current.sanity,
            neuroticism=big_five["N"],
        )
        
        # Get agenda context for the response
        agenda_context = self.tree_manager.tree.agenda.to_prompt_section() or "No current agenda."
        
        prompt = format_direct_response_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            message=user_message,
            mood=mood,
            big_five=big_five,
            agenda_context=agenda_context,
        )
        
        response = await self.speaker_llm.generate_response(prompt, max_tokens=50)
        return response.strip()
    
    # =========================================================================
    # PATH B: DEEP LANE (MEMORY/COMPLEX INPUTS)
    # =========================================================================
    
    async def _deep_lane_response(
        self,
        user_message: str,
        route_type: RouteType,
        gatekeeper_latency: float,
    ) -> AsyncGenerator[str, None]:
        """
        Generate response with bridge filler and deep processing.
        
        Research Note: This is the enhanced dual-stream architecture.
        - Stream 1 (Bridge): In-character suspension phrase
        - Stream 2 (Brain): Full psychological analysis + synthesis
        
        The bridge is context-aware (acknowledges the user's question),
        not a generic "Hmm..." filler.
        """
        start_time = time.perf_counter()
        
        # Get current psychological state
        psyche = self.tree_manager.tree.psyche
        current = psyche.current
        big_five = current.current_big_five.to_dict()
        
        mood = get_mood_from_state(
            stress=current.stress_meter,
            sanity=current.sanity,
            neuroticism=big_five["N"],
        )
        
        # Launch both streams in parallel
        bridge_task = asyncio.create_task(
            self._generate_bridge(user_message, mood)
        )
        brain_task = asyncio.create_task(
            self._generate_brain_response(user_message, route_type)
        )
        
        # Wait for and yield bridge (fast path)
        bridge, bridge_latency = await bridge_task
        yield bridge
        
        # Wait for and yield brain response (slow path)
        brain_result = await brain_task
        response, defense, intent, memories = brain_result
        yield response
        
        brain_latency = (time.perf_counter() - start_time) * 1000
        
        # Store complete response
        self._last_response = AdaptiveStreamResponse(
            route_type=route_type.value,
            response=response,
            bridge=bridge,
            defense_used=defense,
            defense_intent=intent,
            retrieved_memories=memories,
            gatekeeper_latency_ms=gatekeeper_latency,
            bridge_latency_ms=bridge_latency,
            brain_latency_ms=brain_latency,
        )
    
    async def _generate_bridge(
        self,
        user_message: str,
        mood: str,
    ) -> Tuple[str, float]:
        """
        Generate in-character bridge/suspension phrase.
        
        Research Note: Unlike generic fillers ("Hmm..."), the bridge
        acknowledges what the user asked, showing active processing.
        """
        start_time = time.perf_counter()
        
        prompt = format_bridge_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            message=user_message,
            mood=mood,
        )
        
        try:
            bridge = await asyncio.wait_for(
                self.speaker_llm.generate_reflex(prompt, max_tokens=20),
                timeout=0.4  # 400ms timeout
            )
            bridge = bridge.strip()
            if not bridge.endswith("..."):
                bridge = bridge + "..."
        except asyncio.TimeoutError:
            # Fallback to generic filler
            bridge = get_fallback_filler(mood)
        except Exception:
            bridge = get_fallback_filler(mood)
        
        latency = (time.perf_counter() - start_time) * 1000
        return bridge, latency
    
    async def _generate_brain_response(
        self,
        user_message: str,
        route_type: RouteType,
    ) -> Tuple[str, Optional[str], Optional[str], List[str]]:
        """
        Generate the main response with psychological processing.
        
        Research Note: This mirrors the original System 2 logic from EgoCore,
        with defense mechanism checks and Intent-Driven HyDE retrieval.
        """
        psyche = self.tree_manager.tree.psyche
        current = psyche.current
        big_five = current.current_big_five.to_dict()
        
        mood = get_mood_from_state(
            stress=current.stress_meter,
            sanity=current.sanity,
            neuroticism=big_five["N"],
        )
        
        # Get active defenses from schema
        active_defenses = [d.value for d in psyche.get_active_defenses()]
        
        # Check defense mechanism activation
        defense_used = None
        defense_intent = None
        retrieved_memories = []
        
        if current.stress_meter >= self.defense_stress_threshold and route_type == RouteType.COMPLEX:
            defense_result = await self._check_defense_activation(
                user_message, active_defenses
            )
            if defense_result:
                defense_used, defense_intent = defense_result
                
                # Intent-Driven HyDE retrieval
                if self.enable_hyde and defense_intent:
                    retrieved_memories = await self._hyde_retrieval(
                        defense_used, defense_intent
                    )
        
        # Get recent events for context
        recent_events = self._get_recent_events_text()
        agenda_context = self.tree_manager.tree.agenda.to_prompt_section() or "No current agenda."
        
        # Synthesize response
        prompt = format_synthesis_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            stress=current.stress_meter,
            mood=mood,
            big_five=big_five,
            defense_mechanism=defense_used,
            intent=defense_intent,
            retrieved_memories="\n".join(retrieved_memories) if retrieved_memories else None,
            recent_events=recent_events,
            user_message=user_message,
            reflex_response="",  # Bridge handled separately
            agenda_context=agenda_context,
        )
        
        response = await self.speaker_llm.generate_response(prompt, max_tokens=150)
        response = response.strip()
        
        return response, defense_used, defense_intent, retrieved_memories
    
    async def _check_defense_activation(
        self,
        trigger_event: str,
        active_defenses: List[str],
    ) -> Optional[Tuple[str, str]]:
        """Check if a defense mechanism should activate."""
        psyche = self.tree_manager.tree.psyche
        
        prompt = format_defense_check_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            stress=psyche.current.stress_meter,
            sanity=psyche.current.sanity,
            active_defenses=active_defenses,
            event=trigger_event,
        )
        
        response = await self.retriever_llm.check_defense(prompt, max_tokens=100)
        
        try:
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if data.get("should_activate") and data.get("mechanism"):
                    return (data["mechanism"], data.get("intent", "cope"))
        except (json.JSONDecodeError, KeyError):
            pass
        
        return None
    
    async def _hyde_retrieval(
        self,
        defense_mechanism: str,
        intent: str,
    ) -> List[str]:
        """Intent-Driven HyDE retrieval."""
        prompt = format_hyde_prompt(
            agent_name=self.tree_manager.tree.agent_name,
            defense_mechanism=defense_mechanism,
            intent=intent,
        )
        
        raw_queries = await self.retriever_llm.generate_hyde_queries(prompt, max_tokens=150)
        
        # Parse numbered list
        queries = []
        for line in raw_queries.split("\n"):
            line = line.strip()
            if line and line[0].isdigit():
                query = line.lstrip("0123456789.)-: ")
                if query:
                    queries.append(query)
        
        # Search for each query
        memories = []
        for query in queries[:3]:
            results = await self.vector_search.search(query, top_k=2)
            memories.extend(results)
        
        return memories[:5]
    
    def _get_recent_events_text(self) -> str:
        """Get formatted recent events."""
        events = self.tree_manager.tree.get_recent_events(count=5)
        lines = []
        for event in events:
            lines.append(event.to_prompt_line())
        return "\n".join(lines)
    
    def get_last_response(self) -> Optional[AdaptiveStreamResponse]:
        """Get the last complete response for debugging."""
        return self._last_response


# =============================================================================
# ADAPTIVE CORE FACTORY
# =============================================================================

def create_adaptive_ego_core(
    tree_manager: TreeManager,
    use_rule_based_gating: bool = True,
    use_mock: bool = True,
) -> AdaptiveEgoCore:
    """
    Create an AdaptiveEgoCore instance.
    
    Args:
        tree_manager: The TreeManager for this agent
        use_rule_based_gating: Use rule-based classification (faster)
        use_mock: Use mock LLMs for testing
        
    Returns:
        Configured AdaptiveEgoCore instance
    """
    if use_mock:
        return AdaptiveEgoCore(
            tree_manager=tree_manager,
            gatekeeper=MockGatekeeper(),
            speaker_llm=MockSpeakerLLM(),
            retriever_llm=MockRetrieverLLM(),
            vector_search=MockVectorSearch(),
            use_rule_based_gating=use_rule_based_gating,
        )
    else:
        return AdaptiveEgoCore(
            tree_manager=tree_manager,
            gatekeeper=TransformersGatekeeper(),
            speaker_llm=TransformersSpeakerLLM(),
            retriever_llm=TransformersRetrieverLLM(),
            vector_search=MockVectorSearch(),
            use_rule_based_gating=use_rule_based_gating,
        )


def create_adaptive_ego_core_from_config(
    tree_manager: TreeManager,
    config: Optional["DualModelConfig"] = None,
    use_rule_based_gating: bool = False,
    use_modelscope: bool = False,
    vector_search: Optional[VectorSearchInterface] = None,
) -> AdaptiveEgoCore:
    """
    Create an AdaptiveEgoCore from a DualModelConfig.
    
    Args:
        tree_manager: The TreeManager for this agent
        config: Model configuration (uses default if None)
        use_rule_based_gating: Use rule-based classification
        use_modelscope: If True, download models from ModelScope (China mirror)
        vector_search: Optional vector search implementation (defaults to ChromaVectorSearch)
        
    Returns:
        Configured AdaptiveEgoCore instance
    """
    try:
        from model_config import DualModelConfig, DEFAULT_CONFIG
        if config is None:
            config = DEFAULT_CONFIG
    except ImportError:
        return create_adaptive_ego_core(tree_manager, use_mock=True)
    
    # Use ChromaVectorSearch if no vector_search provided
    if vector_search is None:
        try:
            from vector_storage import ChromaVectorSearch
            vector_search = ChromaVectorSearch()
        except ImportError:
            # Fallback to mock if ChromaDB not available
            vector_search = MockVectorSearch()
    
    # Gatekeeper uses the reflex model (smallest)
    gatekeeper = TransformersGatekeeper(
        model_name=config.reflex_model.model_name,
        use_modelscope=use_modelscope,
    )
    
    retriever_llm = TransformersRetrieverLLM(
        model_name=config.retriever_model.model_name,
        lora_path=config.retriever_lora_path or config.retriever_model.lora_path,
        use_modelscope=use_modelscope,
    )
    
    speaker_llm = TransformersSpeakerLLM(
        reflex_model=config.reflex_model.model_name,
        response_model=config.speaker_model.model_name,
        lora_path=config.speaker_lora_path or config.speaker_model.lora_path,
        use_modelscope=use_modelscope,
    )
    
    return AdaptiveEgoCore(
        tree_manager=tree_manager,
        gatekeeper=gatekeeper,
        speaker_llm=speaker_llm,
        retriever_llm=retriever_llm,
        vector_search=vector_search,
        use_rule_based_gating=use_rule_based_gating,
    )
