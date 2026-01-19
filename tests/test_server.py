"""
Tests for Server (Stage 5).

Validates:
1. Server endpoints
2. WebSocket connectivity
3. Event injection
"""

import pytest
from fastapi.testclient import TestClient

# Import server app after patching to avoid startup issues
import sys
sys.path.insert(0, '/root/persona')


class TestServerEndpoints:
    """Test server REST endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client with fresh server."""
        from server import app, tree_manager, mem_listener, ego_core
        from tree_manager import create_manager_for_character
        from mem_listener import MemListener
        from ego_core import EgoCore, MockAsyncLLM
        
        # Initialize global state for testing
        import server
        server.tree_manager = create_manager_for_character("TestBot")
        server.mem_listener = MemListener(server.tree_manager, auto_classify=False)
        server.ego_core = EgoCore(server.tree_manager, llm=MockAsyncLLM())
        
        return TestClient(app)
    
    def test_get_tree(self, client):
        """Test GET /tree endpoint."""
        response = client.get("/tree")
        assert response.status_code == 200
        
        data = response.json()
        assert "agent_name" in data
        assert "psyche" in data
        assert "saga_stats" in data
    
    def test_get_psyche(self, client):
        """Test GET /psyche endpoint."""
        response = client.get("/psyche")
        assert response.status_code == 200
        
        data = response.json()
        assert "base" in data
        assert "current" in data
        assert "drift" in data
    
    def test_get_saga(self, client):
        """Test GET /saga endpoint."""
        response = client.get("/saga")
        assert response.status_code == 200
        
        data = response.json()
        assert "nodes" in data
        assert "stats" in data
    
    def test_post_event(self, client):
        """Test POST /event endpoint."""
        response = client.post("/event", json={
            "content": "Test event happened!",
            "valence": "POSITIVE",
            "importance": 0.7
        })
        assert response.status_code == 200
        
        data = response.json()
        assert "event_id" in data
        assert "classification" in data
    
    def test_post_tick(self, client):
        """Test POST /tick endpoint."""
        response = client.post("/tick")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "recovery applied"
    
    def test_post_chat(self, client):
        """Test POST /chat endpoint."""
        response = client.post("/chat", json={
            "message": "Hello bot!"
        })
        assert response.status_code == 200
        
        data = response.json()
        assert "reflex" in data
        assert "reflection" in data
        assert "full_response" in data
        assert "latency_ms" in data


class TestEventInjection:
    """Test event injection and state updates."""
    
    @pytest.fixture
    def client(self):
        from server import app
        import server
        from tree_manager import create_manager_for_character
        from mem_listener import MemListener
        from ego_core import EgoCore, MockAsyncLLM
        
        server.tree_manager = create_manager_for_character("TestBot")
        server.mem_listener = MemListener(server.tree_manager, auto_classify=False)
        server.ego_core = EgoCore(server.tree_manager, llm=MockAsyncLLM())
        
        return TestClient(app)
    
    def test_negative_event_updates_saga(self, client):
        """Negative event should add to saga."""
        # Get initial count
        initial = client.get("/saga").json()
        initial_count = len(initial["nodes"])
        
        # Inject event
        client.post("/event", json={
            "content": "Game Over - Lost!",
            "valence": "NEGATIVE",
            "importance": 0.8
        })
        
        # Check saga updated
        after = client.get("/saga").json()
        assert len(after["nodes"]) == initial_count + 1
    
    def test_multiple_events(self, client):
        """Multiple events should all be recorded."""
        for i in range(5):
            client.post("/event", json={
                "content": f"Event {i}",
                "valence": "NEUTRAL",
                "importance": 0.5
            })
        
        saga = client.get("/saga").json()
        assert len(saga["nodes"]) >= 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
