"""
Ego-Tree FastAPI Server: REST + WebSocket API for the Living Brain.

Research Note: This server exposes the complete Ego-Tree system through
a clean API that supports:
1. Real-time chat with dual-stream response
2. Event injection for testing psychological dynamics
3. Tree state inspection for debugging
4. WebSocket for live dashboard updates

The WebSocket support enables the dashboard to show real-time animations
of the Rubber Band snapping and Accordion compressing.
"""

from __future__ import annotations
import asyncio
import json
from datetime import datetime
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from schema import (
    MemoryTree,
    RawEventNode,
    SummaryNode,
    IndexNode,
    RootNode,
    EmotionalValence,
)
from tree_manager import TreeManager, create_manager_for_character
from mem_listener import MemListener, TransformersMemLLM, MAX_RAW_NODES, MAX_SUMMARY_NODES
from psych_engine import PsychEngine
from ego_core import EgoCore, MockAsyncLLM, create_adaptive_ego_core_from_config
from model_config import DualModelConfig
from character_config import CharacterConfig, load_character, create_default_character


# =============================================================================
# GLOBAL STATE
# =============================================================================

# The agent instance (created on startup)
tree_manager: Optional[TreeManager] = None
mem_listener: Optional[MemListener] = None
ego_core: Optional[EgoCore] = None

# Connected WebSocket clients
websocket_clients: List[WebSocket] = []


# =============================================================================
# LIFECYCLE
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the agent on startup."""
    global tree_manager, mem_listener, ego_core
    
    import os
    from pathlib import Path
    
    use_modelscope = os.getenv("USE_MODELSCOPE", "false").lower() == "true"
    use_real_llm = os.getenv("USE_REAL_LLM", "true").lower() == "true"
    character_name = os.getenv("CHARACTER", "nyx_shadowmoon")
    
    if use_modelscope:
        print("🌐 Using ModelScope for model downloads")
    
    # Load character configuration from YAML
    try:
        char_config = load_character(character_name)
        print(f"📜 Loaded character config: {char_config.name}")
    except FileNotFoundError:
        print(f"⚠️ Character '{character_name}' not found, using defaults")
        char_config = create_default_character("NyxShadowMoon")
    
    # Create tree manager with character personality
    tree_manager = create_manager_for_character(
        name=char_config.name,
        openness=char_config.openness,
        conscientiousness=char_config.conscientiousness,
        extraversion=char_config.extraversion,
        agreeableness=char_config.agreeableness,
        neuroticism=char_config.neuroticism,
        resilience=char_config.resilience,
    )
    
    # Set Root node from character config
    tree_manager.tree.root = RootNode(
        name=char_config.name,
        race=char_config.race,
        lore=char_config.lore,
        catchphrases=char_config.catchphrases,
        speech_rules=char_config.speech_rules,
        tone=char_config.tone,
    )
    tree_manager.tree.agent_name = char_config.name  # Legacy compatibility
    
    # Set Agenda from character config (can be updated at runtime via API)
    if char_config.initial_goal:
        tree_manager.tree.agenda.current_goal = char_config.initial_goal
    if char_config.initial_tasks:
        for task in char_config.initial_tasks:
            tree_manager.tree.agenda.push_task(task)
    if char_config.long_term_aspirations:
        tree_manager.tree.agenda.long_term_aspirations = list(char_config.long_term_aspirations)
    
    # Initialize LLM for memory operations
    if use_real_llm:
        mem_llm = TransformersMemLLM(
            model_name="Qwen/Qwen3-0.6B",
            use_modelscope=use_modelscope,
        )
        print("🧠 Using real LLM for memory operations")
    else:
        mem_llm = None  # Use MockLLM
        print("🧪 Using mock LLM for memory operations")
    
    # Initialize ChromaDB cold storage for long-term memory
    try:
        from vector_storage import ChromaColdStorage
        cold_storage = ChromaColdStorage(persist_directory="./chroma_db")
        print("💾 Using ChromaDB for long-term memory storage")
    except ImportError:
        from mem_listener import MockColdStorage
        cold_storage = MockColdStorage()
        print("⚠️ ChromaDB not available, using mock cold storage")
    
    # Initialize memory listener with token budget thresholds
    mem_listener = MemListener(
        tree_manager,
        llm=mem_llm,
        cold_storage=cold_storage,
        max_raw_nodes=MAX_RAW_NODES,      # 20 events
        max_summary_nodes=MAX_SUMMARY_NODES,  # 10 summaries
        auto_classify=True,
    )
    
    # Load model config for ego core
    config_path = Path("config_4060.json")
    if config_path.exists():
        config = DualModelConfig.from_json(str(config_path))
        print(f"📦 Loaded model config from {config_path}")
    else:
        config = DualModelConfig.default()
        print("📦 Using default model config")
    
    # Initialize ego core
    ego_core = create_adaptive_ego_core_from_config(tree_manager, config, use_modelscope=use_modelscope)
    
    # Warmup models
    print("🔥 Warming up models (compiling CUDA kernels)...")
    await ego_core.generate_response_sync("What is your name?")
    print("✅ Warmup complete")
    
    print(f"🧠 Ego-Tree agent initialized: {char_config.name}")
    
    yield
    
    print("🌙 Shutting down Ego-Tree...")


# =============================================================================
# APP SETUP
# =============================================================================

app = FastAPI(
    title="Ego-Tree API",
    description="The Living Brain of a VTuber",
    version="1.0.0",
    lifespan=lifespan,
)


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reflex: str
    reflection: str
    full_response: str
    defense_used: Optional[str] = None
    latency_ms: dict


class EventRequest(BaseModel):
    content: str
    valence: Optional[str] = None  # POSITIVE, NEGATIVE, NEUTRAL
    importance: float = 0.5


class EventResponse(BaseModel):
    event_id: str
    classification: dict
    tree_stats: dict


class TreeStateResponse(BaseModel):
    agent_name: str
    psyche: dict
    saga_stats: dict
    agenda: dict


class PsycheSnapshot(BaseModel):
    base: dict
    current: dict
    drift: float
    active_defenses: List[str]


# =============================================================================
# REST ENDPOINTS
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the dashboard HTML."""
    try:
        with open("dashboard.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Dashboard not found</h1><p>Run from project root</p>")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a chat message and receive dual-stream response.
    
    Research Note: The response includes both the fast reflex and slow
    reflection, allowing the frontend to display them sequentially
    for the "latency masking" effect.
    """
    if not ego_core:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    # Generate response
    response = await ego_core.generate_response_sync(request.message)
    
    # Add event to memory - user messages are classified for psychological impact
    mem_listener.process_event(
        content=f"User: {request.message}",
        importance_score=0.6,
        tags=["chat", "user_message"],
        skip_classification=False,  # Classify user messages for personality impact
    )
    mem_listener.process_event(
        content=f"Agent: {response.full_response()}",
        importance_score=0.5,
        tags=["chat", "agent_response"],
        skip_classification=True,  # Don't classify our own output
    )
    
    # Broadcast update to WebSocket clients
    await broadcast_state_update()
    
    # AdaptiveStreamResponse uses different attribute names
    # bridge = System 1 filler (or None for DIRECT route)
    # response.response = System 2 full answer
    return ChatResponse(
        reflex=response.bridge or "",  # May be None for DIRECT path
        reflection=response.response,
        full_response=response.full_response(),
        defense_used=response.defense_used,
        latency_ms={
            "system1": response.bridge_latency_ms,
            "system2": response.brain_latency_ms,
        },
    )


@app.post("/event", response_model=EventResponse)
async def inject_event(request: EventRequest):
    """
    Inject an event into the agent's experience stream.
    
    Use this to test psychological dynamics:
    - "Game Over - Lost to final boss" (negative, high importance)
    - "Chat is praising the stream!" (positive)
    - "Controller disconnected" (negative, triggers defense)
    """
    if not mem_listener:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    # Map valence string to enum
    valence_map = {
        "POSITIVE": EmotionalValence.POSITIVE,
        "NEGATIVE": EmotionalValence.NEGATIVE,
        "NEUTRAL": EmotionalValence.NEUTRAL,
        "VERY_POSITIVE": EmotionalValence.VERY_POSITIVE,
        "VERY_NEGATIVE": EmotionalValence.VERY_NEGATIVE,
    }
    valence = valence_map.get(request.valence, None)
    
    # Process event
    event = mem_listener.process_event(
        content=request.content,
        emotional_valence=valence,
        importance_score=request.importance,
        tags=["injected_event"],
    )
    
    # Broadcast update
    await broadcast_state_update()
    
    return EventResponse(
        event_id=event.id,
        classification={
            "valence": event.emotional_valence.value,
            "importance": event.importance_score,
        },
        tree_stats=mem_listener.get_stats(),
    )


@app.get("/tree", response_model=TreeStateResponse)
async def get_tree_state():
    """Get the complete tree state for debugging."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    tree = tree_manager.tree
    psyche = tree.psyche
    
    # Count node types
    raw_count = sum(1 for n in tree.saga if isinstance(n, RawEventNode))
    summary_count = sum(1 for n in tree.saga if isinstance(n, SummaryNode))
    index_count = sum(1 for n in tree.saga if isinstance(n, IndexNode))
    
    return TreeStateResponse(
        agent_name=tree.agent_name,
        psyche={
            "base": psyche.base.base_big_five.to_dict(),
            "current": psyche.current.current_big_five.to_dict(),
            "stress": psyche.current.stress_meter,
            "sanity": psyche.current.sanity,
            "drift": psyche.get_personality_drift(),
            "active_defenses": [d.value for d in psyche.get_active_defenses()],
        },
        saga_stats={
            "raw_events": raw_count,
            "summaries": summary_count,
            "archived": index_count,
            "total": len(tree.saga),
        },
        agenda={
            "current_goal": tree.agenda.current_goal,
            "tasks": tree.agenda.task_queue,
        },
    )


@app.get("/psyche", response_model=PsycheSnapshot)
async def get_psyche():
    """Get just the psychological state for the Rubber Band visualization."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    psyche = tree_manager.tree.psyche
    
    return PsycheSnapshot(
        base=psyche.base.base_big_five.to_dict(),
        current=psyche.current.current_big_five.to_dict(),
        drift=psyche.get_personality_drift(),
        active_defenses=[d.value for d in psyche.get_active_defenses()],
    )


@app.post("/tick")
async def tick_recovery():
    """Apply one tick of psychological recovery (Rubber Band snap-back)."""
    if not mem_listener:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    mem_listener.tick_recovery(time_units=1.0)
    
    await broadcast_state_update()
    
    return {"status": "recovery applied"}


# =============================================================================
# AGENDA MANAGEMENT (Manual Control for Streamer)
# =============================================================================

class AgendaUpdateRequest(BaseModel):
    """Request to update the agenda."""
    current_goal: Optional[str] = None
    long_term_aspirations: Optional[List[str]] = None


class TaskRequest(BaseModel):
    """Request to add a task."""
    task: str


@app.get("/agenda")
async def get_agenda():
    """
    Get the current agenda (what the agent is doing).
    
    Agenda is for MANUAL control by the streamer, not auto-updated by chat.
    """
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    agenda = tree_manager.tree.agenda
    return {
        "current_goal": agenda.current_goal,
        "task_queue": [{"task": item.task, "completed": item.completed} for item in agenda.task_queue],
        "long_term_aspirations": agenda.long_term_aspirations,
    }


@app.post("/agenda")
async def update_agenda(request: AgendaUpdateRequest):
    """
    Update the agenda (set goal, aspirations).
    
    This is for MANUAL control by the streamer.
    """
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    agenda = tree_manager.tree.agenda
    
    if request.current_goal is not None:
        agenda.current_goal = request.current_goal
    if request.long_term_aspirations is not None:
        agenda.long_term_aspirations = list(request.long_term_aspirations)
    
    await broadcast_state_update()
    
    return {
        "status": "agenda updated",
        "current_goal": agenda.current_goal,
        "task_queue": [{"task": item.task, "completed": item.completed} for item in agenda.task_queue],
    }


@app.post("/agenda/task")
async def add_task(request: TaskRequest):
    """Add a task to the queue."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    tree_manager.tree.agenda.push_task(request.task)
    
    await broadcast_state_update()
    
    return {
        "status": "task added",
        "task_queue": [{"task": item.task, "completed": item.completed} for item in tree_manager.tree.agenda.task_queue],
    }


@app.patch("/agenda/task/{index}")
async def toggle_task(index: int):
    """Toggle the completion status of a task by index."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    agenda = tree_manager.tree.agenda
    
    if index < 0 or index >= len(agenda.task_queue):
        raise HTTPException(status_code=400, detail="Invalid task index")
    
    new_status = agenda.toggle_task(index)
    
    await broadcast_state_update()
    
    return {
        "status": "task toggled",
        "index": index,
        "completed": new_status,
        "task_queue": [{"task": item.task, "completed": item.completed} for item in agenda.task_queue],
    }


@app.delete("/agenda/task/{index}")
async def delete_task(index: int):
    """Remove a task by index."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    agenda = tree_manager.tree.agenda
    
    if index < 0 or index >= len(agenda.task_queue):
        raise HTTPException(status_code=400, detail="Invalid task index")
    
    removed = agenda.task_queue.pop(index)
    
    await broadcast_state_update()
    
    return {
        "status": "task removed",
        "removed_task": {"task": removed.task, "completed": removed.completed},
        "task_queue": [{"task": item.task, "completed": item.completed} for item in agenda.task_queue],
    }


@app.get("/saga")
async def get_saga():
    """Get the saga nodes for Accordion visualization."""
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    nodes = []
    for node in tree_manager.tree.saga:
        if isinstance(node, RawEventNode):
            nodes.append({
                "type": "raw",
                "id": node.id,
                "content": node.content[:100] + "..." if len(node.content) > 100 else node.content,
                "timestamp": node.timestamp.isoformat(),
                "valence": node.emotional_valence.value,
            })
        elif isinstance(node, SummaryNode):
            nodes.append({
                "type": "summary",
                "id": node.id,
                "content": node.summary_text[:100] + "..." if len(node.summary_text) > 100 else node.summary_text,
                "event_count": node.event_count,
                "time_range": f"{node.time_range_start.strftime('%H:%M')} - {node.time_range_end.strftime('%H:%M')}",
            })
        elif isinstance(node, IndexNode):
            nodes.append({
                "type": "index",
                "id": node.id,
                "title": node.chapter_title,
                "event_count": node.event_count,
            })
    
    return {"nodes": nodes, "stats": mem_listener.get_stats() if mem_listener else {}}


@app.get("/memory")
async def get_memory_tree():
    """
    Get the complete memory tree for Accordion visualization.
    
    Returns all four branches:
    - Root (Core Identity): Static character info
    - Psyche (PersonaForge): Psychological state
    - Agenda (Live Context): Current goals and tasks
    - Saga (Episodic History): Events and summaries
    """
    if not tree_manager:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    tree = tree_manager.tree
    psyche = tree.psyche
    
    # Root (Core Identity)
    root_data = {
        "name": tree.root.name,
        "race": tree.root.race,
        "lore": tree.root.lore[:200] + "..." if len(tree.root.lore) > 200 else tree.root.lore,
        "catchphrases": tree.root.catchphrases[:5],
        "speech_rules": tree.root.speech_rules[:5],
        "tone": tree.root.tone,
    }
    
    # Psyche State (PersonaForge)
    psyche_data = {
        "base_personality": psyche.base.base_big_five.to_dict(),
        "current_personality": psyche.current.current_big_five.to_dict(),
        "resilience": psyche.base.resilience,
        "stress": psyche.current.stress_meter,
        "sanity": psyche.current.sanity,
        "drift": psyche.get_personality_drift(),
        "active_defenses": [d.value for d in psyche.get_active_defenses()],
    }
    
    # Agenda (Live Context)
    agenda_data = {
        "current_goal": tree.agenda.current_goal,
        "task_queue": [{"task": item.task, "completed": item.completed} for item in tree.agenda.task_queue[:10]],
        "long_term_aspirations": tree.agenda.long_term_aspirations[:5],
    }
    
    # Saga nodes (Episodic History)
    saga_nodes = []
    for node in tree.saga:
        if isinstance(node, RawEventNode):
            saga_nodes.append({
                "type": "raw",
                "id": node.id,
                "content": node.content[:100] + "..." if len(node.content) > 100 else node.content,
                "timestamp": node.timestamp.isoformat(),
                "valence": node.emotional_valence.value,
                "importance": node.importance_score,
            })
        elif isinstance(node, SummaryNode):
            saga_nodes.append({
                "type": "summary",
                "id": node.id,
                "content": node.summary_text[:100] + "..." if len(node.summary_text) > 100 else node.summary_text,
                "event_count": node.event_count,
                "time_range": f"{node.time_range_start.strftime('%H:%M')} - {node.time_range_end.strftime('%H:%M')}",
                "importance": node.importance_score,
            })
        elif isinstance(node, IndexNode):
            saga_nodes.append({
                "type": "index",
                "id": node.id,
                "title": node.chapter_title,
                "event_count": node.event_count,
            })
    
    # Saga stats
    raw_count = sum(1 for n in tree.saga if isinstance(n, RawEventNode))
    summary_count = sum(1 for n in tree.saga if isinstance(n, SummaryNode))
    index_count = sum(1 for n in tree.saga if isinstance(n, IndexNode))
    
    return {
        "root": root_data,
        "psyche": psyche_data,
        "agenda": agenda_data,
        "saga": {
            "nodes": saga_nodes,
            "stats": {
                "raw_events": raw_count,
                "summaries": summary_count,
                "archived_chapters": index_count,
                "total": len(tree.saga),
            }
        }
    }


# =============================================================================
# WEBSOCKET
# =============================================================================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket for real-time state updates.
    
    Research Note: The WebSocket enables the dashboard to show
    live animations without polling. Each state change broadcasts
    the new psyche and saga state to all connected clients.
    """
    await websocket.accept()
    websocket_clients.append(websocket)
    
    try:
        # Send initial state
        await send_state_to_client(websocket)
        
        # Keep connection alive and handle any incoming messages
        while True:
            data = await websocket.receive_text()
            
            # Handle ping
            if data == "ping":
                await websocket.send_text("pong")
    
    except WebSocketDisconnect:
        websocket_clients.remove(websocket)


async def send_state_to_client(websocket: WebSocket):
    """Send current state to a specific client."""
    if not tree_manager:
        return
    
    psyche = tree_manager.tree.psyche
    
    state = {
        "type": "state_update",
        "timestamp": datetime.now().isoformat(),
        "psyche": {
            "base": psyche.base.base_big_five.to_dict(),
            "current": psyche.current.current_big_five.to_dict(),
            "stress": psyche.current.stress_meter,
            "sanity": psyche.current.sanity,
            "drift": psyche.get_personality_drift(),
        },
        "saga_stats": mem_listener.get_stats() if mem_listener else {},
    }
    
    await websocket.send_text(json.dumps(state))


async def broadcast_state_update():
    """Broadcast state update to all connected clients."""
    for client in websocket_clients[:]:  # Copy list to handle disconnections
        try:
            await send_state_to_client(client)
        except Exception:
            websocket_clients.remove(client)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting Ego-Tree server...")
    print("📊 Dashboard: http://localhost:8000")
    print("📖 API docs: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
