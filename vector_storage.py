"""
Vector Storage: ChromaDB-based implementations for long-term memory.

This module provides real implementations of ColdStorageInterface and
VectorSearchInterface using ChromaDB for persistent vector storage.
"""

import chromadb
from chromadb.utils import embedding_functions
from typing import List, Optional, Dict, Any
from uuid import uuid4


# =============================================================================
# CHROMA COLD STORAGE (For MemListener)
# =============================================================================

class ChromaColdStorage:
    """
    ChromaDB-based cold storage for archived memories.
    
    Implements ColdStorageInterface from mem_listener.py.
    Used by TreeManager.archive_to_cold_storage() to persist SummaryNodes.
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "memory_archive",
    ):
        """
        Initialize ChromaDB cold storage.
        
        Args:
            persist_directory: Directory for persistent storage
            collection_name: Name of the collection for archived memories
        """
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Use default embedding function (all-MiniLM-L6-v2)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"description": "Archived memories from Ego-Tree saga"}
        )
    
    def store(self, text: str, metadata: Dict[str, Any] = None) -> str:
        """
        Store text in cold storage and return vector_id.
        
        Args:
            text: The text content to store (e.g., summary text)
            metadata: Optional metadata (e.g., event_count, time_range)
            
        Returns:
            The vector_id assigned to this document
        """
        vector_id = str(uuid4())
        
        self.collection.add(
            ids=[vector_id],
            documents=[text],
            metadatas=[metadata or {}],
        )
        
        return vector_id
    
    def retrieve(self, vector_id: str) -> Optional[str]:
        """
        Retrieve text by vector_id.
        
        Args:
            vector_id: The ID returned by store()
            
        Returns:
            The stored text, or None if not found
        """
        result = self.collection.get(ids=[vector_id])
        
        if result and result["documents"]:
            return result["documents"][0]
        return None


# =============================================================================
# CHROMA VECTOR SEARCH (For EgoCore)
# =============================================================================

class ChromaVectorSearch:
    """
    ChromaDB-based vector similarity search for memory retrieval.
    
    Implements VectorSearchInterface from ego_core.py.
    Used by EgoCore._hyde_retrieval() to find relevant memories.
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "memory_archive",
    ):
        """
        Initialize ChromaDB vector search.
        
        Args:
            persist_directory: Directory for persistent storage (same as ColdStorage)
            collection_name: Name of the collection to search
        """
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Use same embedding function as storage
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )
    
    async def search(self, query: str, top_k: int = 3) -> List[str]:
        """
        Search for similar memories.
        
        Args:
            query: The search query (e.g., hypothetical memory from HyDE)
            top_k: Number of results to return
            
        Returns:
            List of memory strings matching the query
        """
        # ChromaDB query is synchronous, but we wrap it for the async interface
        if self.collection.count() == 0:
            return []
        
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
        )
        
        if results and results["documents"]:
            return results["documents"][0]  # First query's results
        return []


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_chroma_storage(
    persist_directory: str = "./chroma_db",
    collection_name: str = "memory_archive",
) -> tuple:
    """
    Create connected ChromaColdStorage and ChromaVectorSearch instances.
    
    Returns:
        Tuple of (cold_storage, vector_search)
    """
    cold_storage = ChromaColdStorage(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    vector_search = ChromaVectorSearch(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    return cold_storage, vector_search
