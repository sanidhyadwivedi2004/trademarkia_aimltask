"""
Part 4: FastAPI Service

Implements three endpoints:
- POST /query: Semantic search with cache
- GET /cache/stats: Cache statistics
- DELETE /cache: Flush cache

State Management:
- Cache persists across requests (in-memory, per-process)
- Embedding model loaded once at startup
- Vector database connection maintained
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from semantic_cache import SemanticCache
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Semantic Search API",
    description="Semantic search with fuzzy clustering and intelligent caching",
    version="1.0.0"
)

# Global state (initialized at startup)
model: Optional[SentenceTransformer] = None
cache: Optional[SemanticCache] = None
vector_db: Optional[chromadb.Collection] = None
cluster_centers: Optional[np.ndarray] = None
membership_matrix: Optional[np.ndarray] = None

# Request/Response models
class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language search query", min_length=1)

class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    result: Dict[str, Any]
    dominant_cluster: int

class CacheStats(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float
    clusters_used: int
    similarity_threshold: float

class CacheFlushResponse(BaseModel):
    message: str
    entries_cleared: int

@app.on_event("startup")
async def startup_event():
    """Initialize models and database connections at startup."""
    global model, cache, vector_db, cluster_centers, membership_matrix
    
    print("Loading embedding model...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    print("Initializing semantic cache...")
    cache = SemanticCache(similarity_threshold=0.88)
    
    print("Connecting to vector database...")
    client = chromadb.PersistentClient(path="./chroma_db")
    try:
        vector_db = client.get_collection("newsgroups")
        print(f"Connected to vector database with {vector_db.count()} documents")
    except Exception as e:
        print(f"Warning: Could not load vector database: {e}")
        print("Run 'python prepare_data.py' first to set up the database")
    
    print("Loading cluster data...")
    try:
        cluster_centers = np.load("cluster_centers.npy")
        membership_matrix = np.load("membership_matrix.npy")
        print(f"Loaded {len(cluster_centers)} cluster centers")
    except FileNotFoundError:
        print("Warning: Cluster data not found")
        print("Run 'python fuzzy_clustering.py' to generate clusters")
    
    print("API ready!")

def assign_to_cluster(embedding: np.ndarray) -> int:
    """Assign an embedding to its dominant cluster."""
    if cluster_centers is None:
        return 0
    
    distances = np.linalg.norm(cluster_centers - embedding, axis=1)
    return int(np.argmin(distances))

def compute_fuzzy_membership(embedding: np.ndarray) -> np.ndarray:
    """Compute fuzzy membership distribution for an embedding."""
    if cluster_centers is None:
        return np.array([1.0])
    
    # Use same formula as fuzzy c-means
    m = 2.0  # fuzziness parameter
    distances = np.linalg.norm(cluster_centers - embedding, axis=1)
    
    membership = np.zeros(len(cluster_centers))
    for j in range(len(cluster_centers)):
        if distances[j] == 0:
            membership[j] = 1.0
            return membership
        else:
            membership[j] = 1.0 / np.sum((distances[j] / distances) ** (2 / (m - 1)))
    
    return membership

def search_documents(query_embedding: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
    """Search vector database for relevant documents."""
    if vector_db is None:
        return {
            'documents': [],
            'error': 'Vector database not initialized'
        }
    
    # Query vector database
    results = vector_db.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=['documents', 'metadatas', 'distances']
    )
    
    # Format results
    documents = []
    for i in range(len(results['documents'][0])):
        doc = {
            'text': results['documents'][0][i][:300] + "...",  # Truncate for API response
            'metadata': results['metadatas'][0][i],
            'distance': float(results['distances'][0][i])
        }
        documents.append(doc)
    
    return {
        'documents': documents,
        'count': len(documents)
    }

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Process a semantic search query.
    
    Checks semantic cache first. On miss, searches vector database,
    caches the result, and returns it.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    query = request.query
    
    # Generate query embedding
    query_embedding = model.encode(query)
    
    # Check cache
    cache_result = cache.get(query, query_embedding)
    
    if cache_result:
        # Cache hit
        entry, similarity, cluster_id = cache_result
        
        return QueryResponse(
            query=query,
            cache_hit=True,
            matched_query=entry['query'],
            similarity_score=similarity,
            result=entry['result'],
            dominant_cluster=cluster_id
        )
    else:
        # Cache miss - compute result
        dominant_cluster = assign_to_cluster(query_embedding)
        membership = compute_fuzzy_membership(query_embedding)
        
        # Search documents
        search_results = search_documents(query_embedding, top_k=5)
        
        # Build result
        result = {
            'search_results': search_results,
            'fuzzy_membership': {
                f'cluster_{i}': float(membership[i]) 
                for i in range(len(membership)) 
                if membership[i] > 0.1  # Only show significant memberships
            }
        }
        
        # Store in cache
        cache.put(query, query_embedding, result, dominant_cluster)
        
        return QueryResponse(
            query=query,
            cache_hit=False,
            matched_query=None,
            similarity_score=None,
            result=result,
            dominant_cluster=dominant_cluster
        )

@app.get("/cache/stats", response_model=CacheStats)
async def cache_stats_endpoint():
    """Get current cache statistics."""
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache not initialized")
    
    stats = cache.get_stats()
    return CacheStats(**stats)

@app.delete("/cache", response_model=CacheFlushResponse)
async def flush_cache_endpoint():
    """Flush the entire cache and reset statistics."""
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache not initialized")
    
    stats = cache.get_stats()
    entries_cleared = stats['total_entries']
    
    cache.clear()
    
    return CacheFlushResponse(
        message="Cache flushed successfully",
        entries_cleared=entries_cleared
    )

@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "message": "Semantic Search API",
        "endpoints": {
            "POST /query": "Submit a semantic search query",
            "GET /cache/stats": "View cache statistics",
            "DELETE /cache": "Flush the cache"
        },
        "status": "ready" if model is not None else "initializing"
    }

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "cache_initialized": cache is not None,
        "vector_db_connected": vector_db is not None,
        "clusters_loaded": cluster_centers is not None
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
