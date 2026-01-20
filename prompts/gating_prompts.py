"""
Gating Prompts: Adaptive routing for multi-path inference.

Research Note: This module implements the "Gatekeeper" pattern for intelligent
input routing. Instead of always triggering the heavy dual-stream pipeline,
we first classify the input to determine the appropriate processing path:

1. SIMPLE: Greetings, phatic expressions → Fast direct response
2. MEMORY: Questions requiring recall → Dual-stream with HyDE
3. COMPLEX: Attacks, emotional topics → Dual-stream with defense mechanisms

The Gatekeeper uses a tiny model (0.5B) with ~50ms latency, saving significant
compute on simple interactions while preserving quality for complex ones.
"""

from enum import Enum
from typing import Optional


# =============================================================================
# ROUTE TYPE ENUM
# =============================================================================

class RouteType(str, Enum):
    """Classification of user input for adaptive routing.
    
    Research Note: These categories map to different cognitive demands:
    - SIMPLE: Automatic response (like human phatic communication)
    - MEMORY: Requires episodic memory access
    - COMPLEX: Requires psychological processing and coping
    
    v4 Addition (Cognitive Pacing):
    - DIRECT: System 1 fast path (no filler needed)
    - REFLECTIVE: System 2 slow path (needs thinking time)
    """
    # Legacy v3 categories (backward compatibility)
    SIMPLE = "SIMPLE"   # Greetings, acknowledgments, short reactions
    MEMORY = "MEMORY"   # Questions about past events, what/when/who
    COMPLEX = "COMPLEX" # Attacks, emotional comfort, high-stress topics
    
    # v4 binary categories (Cognitive Pacing)
    DIRECT = "DIRECT"         # Fast lane: no filler, no HyDE, no defense
    REFLECTIVE = "REFLECTIVE" # Deep lane: filler + full pipeline


# =============================================================================
# GATEKEEPER PROMPTS
# =============================================================================

GATEKEEPER_PROMPT = """Classify user input type. Output ONE word only.

**Categories**:
- SIMPLE: Greetings, short reactions (Hi, LOL, Cute, Good morning, Thanks)
- MEMORY: Questions about past/facts (What game yesterday? Who said that?)
- COMPLEX: Criticism, attacks, emotional needs (Why do you fail? I'm sad)

**Input**: "{message}"

**Output**: """


GATEKEEPER_PROMPT_WITH_CONTEXT = """Classify user input type. Output ONE word only.

**Recent Context**: {context_summary}
**Current Stress**: {stress}/100

**Categories**:
- SIMPLE: Greetings, short reactions, simple acknowledgments
- MEMORY: Questions requiring recall of past events or facts
- COMPLEX: Criticism, attacks, emotional support needs, high-stress topics

**Input**: "{message}"

**Output**: """


# =============================================================================
# COGNITIVE ROUTER PROMPT (v4 Binary Routing)
# =============================================================================

ROUTER_PROMPT = """Classify user intent. Output JSON only.

**Categories**:
- DIRECT: Greetings (Hi, Hello, 晚上好), reactions (LOL, Cute, Nice), acknowledgments (OK, Thanks), immediate context (What did you just say?)
- REFLECTIVE: Memory queries (What did you play yesterday?), logical disputes (You're wrong because...), defense triggers (You suck), open-ended topics (How do you feel about...)

**Recent Dialogue**:
{context}

**User**: "{message}"

**Output**: {{"route": "DIRECT"}} or {{"route": "REFLECTIVE"}}
"""

ROUTER_PROMPT_SIMPLE = """Classify: DIRECT or REFLECTIVE.

DIRECT = greetings, reactions, acks
REFLECTIVE = memory, disputes, emotions

User: "{message}"
Output: """


# =============================================================================
# BRIDGE PROMPTS (Latency Masking for Deep Lane)
# =============================================================================

BRIDGE_PROMPT = """You are {agent_name} and need a moment to think or remember.

**User said**: "{message}"
**Your current mood**: {mood}

Generate a SHORT, in-character suspension phrase that:
1. Acknowledges what the user asked (NOT generic like "Hmm...")
2. Does NOT answer the question yet
3. Shows you're processing or remembering
4. Ends with "..." to indicate continuation

**Good examples**:
- "Yesterday's stream? Give me a sec..."
- "That boss fight, right? Let me think..."
- "Oh, you mean when we...?"
- "The thing from earlier? Hold on..."

**Bad examples** (too generic):
- "Hmm..."
- "Let me think..."
- "Uh..."

**Output**: The suspension phrase ONLY, ending with "..." """


# =============================================================================
# FAST LANE PROMPTS (Direct Response for SIMPLE)
# =============================================================================

DIRECT_RESPONSE_PROMPT = """Generate a quick, natural response.

**Character**: {agent_name}
**Mood**: {mood}
**Personality**: O={O:.2f} C={C:.2f} E={E:.2f} A={A:.2f} N={N:.2f}

**Current Agenda**:
{agenda_context}

**User said**: "{message}"

**Instructions**:
Respond naturally and in character. Consider your current goal and tasks.
If asked what you're doing, refer to your agenda. Keep it brief and warm.

**Output**: Your response only, in character."""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def format_gatekeeper_prompt(
    message: str,
    context_summary: Optional[str] = None,
    stress: Optional[float] = None,
) -> str:
    """Format the Gatekeeper classification prompt.
    
    Args:
        message: User's input message
        context_summary: Optional recent context summary
        stress: Optional current stress level
        
    Returns:
        Formatted prompt for classification
    """
    if context_summary and stress is not None:
        return GATEKEEPER_PROMPT_WITH_CONTEXT.format(
            message=message,
            context_summary=context_summary,
            stress=stress,
        )
    return GATEKEEPER_PROMPT.format(message=message)


def format_bridge_prompt(
    agent_name: str,
    message: str,
    mood: str,
) -> str:
    """Format the Bridge/suspension phrase prompt.
    
    Args:
        agent_name: Character name
        message: User's input message
        mood: Current mood label
        
    Returns:
        Formatted prompt for bridge generation
    """
    return BRIDGE_PROMPT.format(
        agent_name=agent_name,
        message=message,
        mood=mood,
    )


def format_direct_response_prompt(
    agent_name: str,
    message: str,
    mood: str,
    big_five: dict,
    agenda_context: str = "No current agenda.",
) -> str:
    """Format the Fast Lane direct response prompt.
    
    Args:
        agent_name: Character name
        message: User's input message
        mood: Current mood label
        big_five: Personality traits dictionary
        agenda_context: Formatted agenda string
        
    Returns:
        Formatted prompt for direct response
    """
    return DIRECT_RESPONSE_PROMPT.format(
        agent_name=agent_name,
        message=message,
        mood=mood,
        O=big_five.get("O", 0.5),
        C=big_five.get("C", 0.5),
        E=big_five.get("E", 0.5),
        A=big_five.get("A", 0.5),
        N=big_five.get("N", 0.5),
        agenda_context=agenda_context,
    )


def format_router_prompt(
    message: str,
    context: str = "",
) -> str:
    """Format the CognitiveRouter classification prompt.
    
    Args:
        message: User's input message
        context: Recent dialogue context (last 2 turns)
        
    Returns:
        Formatted prompt for binary DIRECT/REFLECTIVE classification
    """
    if not context:
        return ROUTER_PROMPT_SIMPLE.format(message=message)
    return ROUTER_PROMPT.format(message=message, context=context)


def parse_router_response(response: str) -> str:
    """Parse CognitiveRouter LLM response.
    
    Args:
        response: Raw LLM output (expected JSON or keyword)
        
    Returns:
        "DIRECT" or "REFLECTIVE"
    """
    import json
    import re
    
    response = response.strip()
    
    # Try JSON parsing first
    try:
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            data = json.loads(json_match.group())
            route = data.get("route", "").upper()
            if route in ("DIRECT", "REFLECTIVE"):
                return route
    except (json.JSONDecodeError, KeyError):
        pass
    
    # Fallback: keyword detection
    response_upper = response.upper()
    if "DIRECT" in response_upper:
        return "DIRECT"
    if "REFLECTIVE" in response_upper:
        return "REFLECTIVE"
    
    # Conservative default
    return "REFLECTIVE"


def classify_by_rules_binary(message: str) -> str:
    """Rule-based binary classification (v4 Cognitive Pacing).
    
    Args:
        message: User's input message
        
    Returns:
        "DIRECT" or "REFLECTIVE"
    """
    route = classify_by_rules(message)
    if route == RouteType.SIMPLE:
        return "DIRECT"
    return "REFLECTIVE"


def parse_route_type(response: str) -> RouteType:
    """Parse LLM response into RouteType.
    
    Args:
        response: Raw LLM output
        
    Returns:
        RouteType enum value (defaults to COMPLEX if unclear)
    """
    response = response.strip().upper()
    
    # Direct match for all route types
    if response in ("SIMPLE", "MEMORY", "COMPLEX", "DIRECT", "REFLECTIVE"):
        return RouteType(response)
    
    # v4 binary routing keywords
    if "DIRECT" in response:
        return RouteType.DIRECT
    if "REFLECTIVE" in response:
        return RouteType.REFLECTIVE
    
    # Legacy fuzzy matching
    if any(word in response for word in ["SIMPLE", "GREET", "HI", "HELLO"]):
        return RouteType.SIMPLE
    if any(word in response for word in ["MEMORY", "RECALL", "REMEMBER", "QUERY"]):
        return RouteType.MEMORY
    
    # Conservative default: when in doubt, use full pipeline
    return RouteType.COMPLEX


# =============================================================================
# RULE-BASED CLASSIFICATION (Fallback)
# =============================================================================

# Common patterns for rule-based fallback
SIMPLE_PATTERNS = [
    # Greetings
    "hi", "hello", "hey", "yo", "sup", "hiya",
    "good morning", "good afternoon", "good evening", "good night",
    "晚上好", "早上好", "你好", "嗨", "哈喽",
    # Reactions
    "lol", "lmao", "haha", "hehe", "xd", "wow", "nice", "cool", "cute",
    "omg", "wtf", "bruh",
    # Acknowledgments
    "ok", "okay", "sure", "thanks", "thank you", "thx", "ty",
    "yes", "yeah", "yep", "no", "nope", "nah",
    # Farewells
    "bye", "goodbye", "cya", "later", "gn", "晚安", "拜拜",
]

MEMORY_PATTERNS = [
    # Question words
    "what did", "what was", "what happened",
    "when did", "when was",
    "who said", "who was", "who did",
    "where did", "where was",
    "how did", "how was",
    # Recall triggers
    "remember", "recall", "yesterday", "earlier", "before",
    "last time", "last stream", "last game",
    "刚才", "之前", "昨天", "上次",
]

COMPLEX_PATTERNS = [
    # Attack/criticism
    "why do you", "why did you", "why can't you",
    "you always", "you never", "you suck",
    "fail", "失败", "为什么总是",
    # Emotional
    "i'm sad", "i'm upset", "i'm angry", "i'm scared",
    "help me", "comfort me", "cheer me up",
    "我很难过", "我很生气",
    # Probing
    "how do you feel", "what do you think about",
    "are you okay", "你还好吗",
]


def classify_by_rules(message: str) -> RouteType:
    """Rule-based classification fallback.
    
    Research Note: This provides a fast (~0ms) fallback when the LLM
    gatekeeper is unavailable or too slow. It's intentionally conservative,
    defaulting to COMPLEX for ambiguous inputs.
    
    Args:
        message: User's input message
        
    Returns:
        RouteType based on pattern matching
    """
    message_lower = message.lower().strip()
    
    # Check COMPLEX first (safety first)
    for pattern in COMPLEX_PATTERNS:
        if pattern in message_lower:
            return RouteType.COMPLEX
    
    # Check MEMORY
    for pattern in MEMORY_PATTERNS:
        if pattern in message_lower:
            return RouteType.MEMORY
    
    # Check SIMPLE
    for pattern in SIMPLE_PATTERNS:
        if message_lower == pattern or message_lower.startswith(pattern + " "):
            return RouteType.SIMPLE
    
    # Short messages are likely simple
    if len(message_lower) < 15 and "?" not in message_lower:
        return RouteType.SIMPLE
    
    # Questions default to MEMORY
    if "?" in message_lower or "？" in message_lower:
        return RouteType.MEMORY
    
    # Conservative default
    return RouteType.COMPLEX
