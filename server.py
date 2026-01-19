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
    EmotionalValence,
)
from tree_manager import TreeManager, create_manager_for_character
from mem_listener import MemListener
from psych_engine import PsychEngine
from ego_core import EgoCore, MockAsyncLLM, create_ego_core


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
    
    # Create agent with interesting personality
    tree_manager = create_manager_for_character(
        name="NyxShadowMoon",
        openness=0.7,
        conscientiousness=0.4,
        extraversion=0.8,
        agreeableness=0.6,
        neuroticism=0.5,
        resilience=0.6,
    )
    
    # Initialize memory listener
    mem_listener = MemListener(
        tree_manager,
        max_raw_nodes=10,
        max_summary_nodes=5,
        auto_classify=True,
    )
    
    # Initialize ego core (use mock LLM for demo)
    import os
    use_modelscope = os.getenv("USE_MODELSCOPE", "false").lower() == "true"
    if use_modelscope:
        print("🌐 Using ModelScope for model downloads")
        
    ego_core = create_ego_core(tree_manager, use_ollama=False, use_modelscope=use_modelscope)
    
    print("🧠 Ego-Tree agent initialized: NyxShadowMoon")
    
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
    
    # Add event to memory
    mem_listener.process_event(
        content=f"User: {request.message}",
        importance_score=0.6,
        tags=["chat", "user_message"],
        skip_classification=True,
    )
    mem_listener.process_event(
        content=f"Agent: {response.stitched_response()}",
        importance_score=0.5,
        tags=["chat", "agent_response"],
        skip_classification=True,
    )
    
    # Broadcast update to WebSocket clients
    await broadcast_state_update()
    
    return ChatResponse(
        reflex=response.reflex,
        reflection=response.reflection,
        full_response=response.stitched_response(),
        defense_used=response.defense_used,
        latency_ms={
            "system1": response.system1_latency_ms,
            "system2": response.system2_latency_ms,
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
