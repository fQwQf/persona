"""
Inference Prompts: LLM prompts for dual-stream response generation.

Research Note: These prompts are designed to support the cognitive decoupling
architecture. System 1 prompts are intentionally minimal to ensure fast
completion, while System 2 prompts leverage the full context for deep reasoning.

The Intent-Driven HyDE prompts are the key innovation: instead of searching for
what the USER asked, we search for what the agent's DEFENSE MECHANISM needs.
This creates psychologically authentic responses where the agent seeks evidence
to support its coping strategy.
"""

from typing import List, Optional


# =============================================================================
# SYSTEM 1: REFLEX PROMPTS (Fast Path)
# =============================================================================

REFLEX_PROMPT = """You are generating an immediate, instinctive reaction.

**Character**: {agent_name}
**Current Mood**: {mood}
**Stress Level**: {stress}/100

**User just said**: "{message}"

**Instructions**:
Generate a brief filler reaction (1-5 words max). This is a reflexive, 
non-committal response to hold the floor while thinking.

**Mood-Based Reactions**:
- Stressed: "Ugh...", "Wait a sec...", "Hold on..."
- Happy: "Haha!", "Oh!", "Nice!"
- Neutral: "Hmm...", "So...", "Well..."
- Anxious: "Um...", "Uhh...", "I-I..."

**Output**: The filler only, nothing else."""


# Pre-computed filler reactions for ultra-fast fallback
FALLBACK_FILLERS = {
    "stressed": ["Ugh...", "Wait a sec...", "Hold on...", "Hmm...", "Let me think..."],
    "happy": ["Haha!", "Oh!", "Nice!", "Ooh!", "Yay!"],
    "sad": ["Ah...", "I see...", "Yeah...", "Mm...", "..."],
    "anxious": ["Um...", "Uhh...", "I-I...", "W-well...", "Erm..."],
    "angry": ["Tch!", "Seriously?", "What?!", "Huh?!", "...!"],
    "neutral": ["Hmm...", "So...", "Well...", "Okay...", "Right..."],
}


# =============================================================================
# SYSTEM 2: REFLECTION PROMPTS (Slow Path)
# =============================================================================

# --- Defense Mechanism Activation ---

DEFENSE_CHECK_PROMPT = """Analyze whether a psychological defense should activate.

**Character**: {agent_name}
**Current State**:
- Stress: {stress}/100
- Sanity: {sanity}/100
- Active Defenses: {active_defenses}

**Trigger Event**: "{event}"

**Available Defense Mechanisms**:
- RATIONALIZATION: Justify failures with logical excuses
- PROJECTION: Attribute own feelings to others
- DENIAL: Refuse to acknowledge painful reality
- DISPLACEMENT: Redirect emotions to safer targets
- REPRESSION: Push painful memories out of awareness

**Output** (JSON only):
```json
{{
  "should_activate": <true|false>,
  "mechanism": "<mechanism_name or null>",
  "intent": "<what the character wants to prove/justify>"
}}
```"""


# --- Intent-Driven HyDE Generation ---

HYDE_GENERATION_PROMPT = """You are generating hypothetical memory fragments.

**Character**: {agent_name}
**Active Defense Mechanism**: {defense_mechanism}
**Defense Intent**: {intent}

**Context**: The character is looking for memories that would support their 
psychological defense. This is NOT about factual accuracy - it's about what
the character WANTS to remember to cope with stress.

**Instructions**:
Generate 3 hypothetical memory fragments that would validate the defense.
These should be plausible things that MIGHT have happened.

**Example** (for RATIONALIZATION of game failure):
1. "I remember the controller disconnecting earlier"
2. "There was definitely input lag during that fight"
3. "The game crashed for other people too, it's not just me"

**Output**: 3 numbered memory fragments, one per line."""


# --- Memory Retrieval Query Formation ---

RETRIEVAL_QUERY_PROMPT = """Convert hypothetical memories into search queries.

**Hypothetical Memories**:
{hyde_memories}

**Instructions**:
For each memory, generate a concise search query (5-10 words) that would
find related actual events in the memory store.

**Output**: 3 search queries, one per line."""


# --- Full Response Synthesis ---

SYNTHESIS_PROMPT = """Generate a complete response incorporating psychological state.

**Character**: {agent_name}
**Current Psychological State**:
- Stress: {stress}/100
- Mood: {mood}
- Personality: O={O:.2f} C={C:.2f} E={E:.2f} A={A:.2f} N={N:.2f}

**Active Defense Mechanism**: {defense_mechanism}
**Defense Intent**: {intent}

**Retrieved Supporting Evidence**:
{retrieved_memories}

**Current Agenda**:
{agenda_context}

**Recent Context**:
{recent_events}

**User Message**: "{user_message}"
**Already Said** (reflex): "{reflex_response}"

**Instructions**:
Generate the character's full response. This should:
1. Flow naturally from the reflex response
2. Incorporate the defense mechanism if active
3. Reference retrieved evidence if available
4. Match the character's personality and current mood
5. Consider the current goal and tasks when relevant

The response should feel like a continuation of the reflex, not a separate thought.

**Output**: The response only, in character."""


# --- Non-Defense Response (Normal Mode) ---

NORMAL_RESPONSE_PROMPT = """Generate a response without active defense mechanisms.

**Character**: {agent_name}
**Current Psychological State**:
- Stress: {stress}/100
- Mood: {mood}
- Personality: O={O:.2f} C={C:.2f} E={E:.2f} A={A:.2f} N={N:.2f}

**Current Agenda**:
{agenda_context}

**Recent Context**:
{recent_events}

**User Message**: "{user_message}"
**Already Said** (reflex): "{reflex_response}"

**Instructions**:
Generate the character's response. This should:
1. Flow naturally from the reflex response
2. Match the character's personality and current mood
3. Be conversational and in character
4. Consider the current goal and tasks when relevant

**Output**: The response only, in character."""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_mood_from_state(stress: float, sanity: float, neuroticism: float) -> str:
    """
    Derive mood label from psychological state.
    
    Research Note: This is a simplified mood inference. In production,
    this could be a more sophisticated model or LLM call.
    """
    if stress > 80 or sanity < 20:
        return "stressed"
    elif stress > 60:
        return "anxious" if neuroticism > 0.6 else "neutral"
    elif stress < 20 and sanity > 80:
        return "happy"
    elif sanity < 40:
        return "sad"
    return "neutral"


def get_fallback_filler(mood: str) -> str:
    """Get a random fallback filler for ultra-fast response."""
    import random
    fillers = FALLBACK_FILLERS.get(mood, FALLBACK_FILLERS["neutral"])
    return random.choice(fillers)


def format_reflex_prompt(
    agent_name: str,
    mood: str,
    stress: float,
    message: str,
) -> str:
    """Format the System 1 reflex prompt."""
    return REFLEX_PROMPT.format(
        agent_name=agent_name,
        mood=mood,
        stress=stress,
        message=message,
    )


def format_defense_check_prompt(
    agent_name: str,
    stress: float,
    sanity: float,
    active_defenses: List[str],
    event: str,
) -> str:
    """Format the defense mechanism check prompt."""
    return DEFENSE_CHECK_PROMPT.format(
        agent_name=agent_name,
        stress=stress,
        sanity=sanity,
        active_defenses=", ".join(active_defenses) if active_defenses else "None",
        event=event,
    )


def format_hyde_prompt(
    agent_name: str,
    defense_mechanism: str,
    intent: str,
) -> str:
    """Format the HyDE generation prompt."""
    return HYDE_GENERATION_PROMPT.format(
        agent_name=agent_name,
        defense_mechanism=defense_mechanism,
        intent=intent,
    )


def format_synthesis_prompt(
    agent_name: str,
    stress: float,
    mood: str,
    big_five: dict,
    defense_mechanism: Optional[str],
    intent: Optional[str],
    retrieved_memories: str,
    recent_events: str,
    user_message: str,
    reflex_response: str,
    agenda_context: str = "No current agenda.",
) -> str:
    """Format the System 2 synthesis prompt."""
    if defense_mechanism:
        return SYNTHESIS_PROMPT.format(
            agent_name=agent_name,
            stress=stress,
            mood=mood,
            O=big_five.get("O", 0.5),
            C=big_five.get("C", 0.5),
            E=big_five.get("E", 0.5),
            A=big_five.get("A", 0.5),
            N=big_five.get("N", 0.5),
            defense_mechanism=defense_mechanism,
            intent=intent or "cope with the situation",
            retrieved_memories=retrieved_memories or "No specific memories retrieved.",
            agenda_context=agenda_context,
            recent_events=recent_events,
            user_message=user_message,
            reflex_response=reflex_response,
        )
    else:
        return NORMAL_RESPONSE_PROMPT.format(
            agent_name=agent_name,
            stress=stress,
            mood=mood,
            O=big_five.get("O", 0.5),
            C=big_five.get("C", 0.5),
            E=big_five.get("E", 0.5),
            A=big_five.get("A", 0.5),
            N=big_five.get("N", 0.5),
            agenda_context=agenda_context,
            recent_events=recent_events,
            user_message=user_message,
            reflex_response=reflex_response,
        )
