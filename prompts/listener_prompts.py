"""
Listener Prompts: LLM prompts for event processing.

Research Note: These prompts are designed for CLASSIFICATION ONLY.
The key insight is that LLMs are unreliable at generating precise
numerical deltas, but excellent at categorical classification.
We leverage this by having the LLM classify, then Python applies
deterministic mappings.
"""

# =============================================================================
# SUMMARIZATION PROMPT (Accordion Folding)
# =============================================================================

FOLD_EVENTS_PROMPT = """You are summarizing a sequence of events for a character's memory.

**Character**: {agent_name}
**Time Period**: {time_start} to {time_end}

**Events to Summarize**:
{events_text}

**Instructions**:
Summarize these {event_count} events into a single narrative paragraph (2-4 sentences).
- Preserve key emotional turning points
- Maintain the narrative arc (what happened first vs. last)
- Note any significant relationship changes or emotional shifts
- Use third person perspective

**Output**: A single paragraph summary, nothing else."""


# =============================================================================
# EVENT CLASSIFICATION PROMPT (Rubber Band Update)
# =============================================================================

CLASSIFY_EVENT_PROMPT = """You are analyzing a streaming event's psychological impact on a character.

**Character**: {agent_name}
**Current State**:
- Stress: {stress}/100
- Personality: O={O:.2f} C={C:.2f} E={E:.2f} A={A:.2f} N={N:.2f}

**Event to Classify**:
{event_content}

**Instructions**:
Classify this event's psychological impact on the character.

**Output Format** (JSON only, no explanation):
```json
{{
  "impact_level": "<MAJOR_SETBACK|MINOR_SETBACK|NEUTRAL|MINOR_BOOST|MAJOR_BOOST>",
  "valence": "<POSITIVE|NEGATIVE|NEUTRAL>",
  "primary_trait_affected": "<openness|conscientiousness|extraversion|agreeableness|neuroticism>",
  "triggers_defense": <true|false>
}}
```

**Classification Guide**:
- MAJOR_SETBACK: Severe criticism, public humiliation, betrayal, major failure
- MINOR_SETBACK: Mild criticism, awkward moment, small mistake
- NEUTRAL: Routine interaction, no emotional significance
- MINOR_BOOST: Compliment, small success, friendly interaction
- MAJOR_BOOST: Overwhelming praise, major achievement, deep connection

**Output**: JSON only."""


# =============================================================================
# CHAPTER TITLE PROMPT (Archival)
# =============================================================================

GENERATE_CHAPTER_TITLE_PROMPT = """Generate a brief chapter title for this narrative period.

**Summary**: {summary_text}

**Instructions**:
Create a concise title (3-6 words) that captures the essence of this period.
Format: "Chapter N: [Title]"

**Examples**:
- "Chapter 1: The Failed Boss Fight"
- "Chapter 2: Making New Friends"
- "Chapter 3: Midnight Confession"

**Output**: The chapter title only, nothing else."""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def format_fold_prompt(
    agent_name: str,
    events: list,
    time_start: str,
    time_end: str,
) -> str:
    """Format the folding prompt with event data."""
    events_text = "\n".join(
        f"- [{e.timestamp.strftime('%H:%M')}] {e.content}" 
        for e in events
    )
    return FOLD_EVENTS_PROMPT.format(
        agent_name=agent_name,
        time_start=time_start,
        time_end=time_end,
        events_text=events_text,
        event_count=len(events),
    )


def format_classify_prompt(
    agent_name: str,
    event_content: str,
    stress: float,
    big_five: dict,
) -> str:
    """Format the classification prompt with state data."""
    return CLASSIFY_EVENT_PROMPT.format(
        agent_name=agent_name,
        event_content=event_content,
        stress=stress,
        O=big_five.get("O", 0.5),
        C=big_five.get("C", 0.5),
        E=big_five.get("E", 0.5),
        A=big_five.get("A", 0.5),
        N=big_five.get("N", 0.5),
    )


def format_chapter_title_prompt(summary_text: str) -> str:
    """Format the chapter title generation prompt."""
    return GENERATE_CHAPTER_TITLE_PROMPT.format(summary_text=summary_text)
