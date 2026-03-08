"""
Test script for the Semantic Search API.

Demonstrates:
1. Cache misses on first queries
2. Cache hits on semantically similar queries
3. Threshold exploration
4. Cache statistics
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_query(query: str, description: str = ""):
    """Send a query to the API and print results."""
    print(f"\n{'='*80}")
    if description:
        print(f"{description}")
    print(f"Query: '{query}'")
    print("-"*80)
    
    response = requests.post(f"{BASE_URL}/query", json={"query": query})
    
    if response.status_code == 200:
        data = response.json()
        
        print(f"Cache Hit: {data['cache_hit']}")
        if data['cache_hit']:
            print(f"Matched Query: '{data['matched_query']}'")
            print(f"Similarity Score: {data['similarity_score']:.3f}")
        print(f"Dominant Cluster: {data['dominant_cluster']}")
        
        # Show search results
        if 'search_results' in data['result']:
            docs = data['result']['search_results']['documents']
            print(f"\nTop {len(docs)} documents:")
            for i, doc in enumerate(docs, 1):
                print(f"  {i}. {doc['text'][:100]}...")
        
        # Show fuzzy membership
        if 'fuzzy_membership' in data['result']:
            print(f"\nFuzzy Cluster Membership:")
            for cluster, membership in sorted(
                data['result']['fuzzy_membership'].items(), 
                key=lambda x: x[1], 
                reverse=True
            ):
                print(f"  {cluster}: {membership:.3f}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

def get_cache_stats():
    """Get and print cache statistics."""
    print(f"\n{'='*80}")
    print("CACHE STATISTICS")
    print("-"*80)
    
    response = requests.get(f"{BASE_URL}/cache/stats")
    
    if response.status_code == 200:
        stats = response.json()
        print(json.dumps(stats, indent=2))
    else:
        print(f"Error: {response.status_code}")

def flush_cache():
    """Flush the cache."""
    print(f"\n{'='*80}")
    print("FLUSHING CACHE")
    print("-"*80)
    
    response = requests.delete(f"{BASE_URL}/cache")
    
    if response.status_code == 200:
        data = response.json()
        print(f"Message: {data['message']}")
        print(f"Entries Cleared: {data['entries_cleared']}")
    else:
        print(f"Error: {response.status_code}")

def main():
    """Run comprehensive API tests."""
    print("="*80)
    print("SEMANTIC SEARCH API TEST")
    print("="*80)
    
    # Check health
    response = requests.get(f"{BASE_URL}/health")
    if response.status_code != 200:
        print("Error: API is not running!")
        print("Start it with: uvicorn api:app --reload")
        return
    
    health = response.json()
    print("\nAPI Health Check:")
    print(json.dumps(health, indent=2))
    
    if not all([health['model_loaded'], health['cache_initialized'], health['vector_db_connected']]):
        print("\nWarning: API is not fully initialized!")
        print("Make sure to run:")
        print("  1. python prepare_data.py")
        print("  2. python fuzzy_clustering.py")
        return
    
    # Test 1: Initial queries (cache misses)
    print("\n" + "="*80)
    print("TEST 1: Initial Queries (Expected: Cache Misses)")
    print("="*80)
    
    test_query(
        "What are the best graphics cards for gaming?",
        "Query about gaming hardware"
    )
    
    test_query(
        "How do I fix a car engine problem?",
        "Query about automotive repair"
    )
    
    test_query(
        "What is the best programming language for beginners?",
        "Query about programming"
    )
    
    get_cache_stats()
    
    # Test 2: Semantically similar queries (cache hits expected)
    print("\n" + "="*80)
    print("TEST 2: Semantically Similar Queries (Expected: Cache Hits)")
    print("="*80)
    
    time.sleep(1)
    
    test_query(
        "Which GPU is good for playing video games?",
        "Similar to first query (gaming hardware)"
    )
    
    test_query(
        "My vehicle's motor is broken, how to repair it?",
        "Similar to second query (automotive repair)"
    )
    
    test_query(
        "What coding language should I learn first?",
        "Similar to third query (programming)"
    )
    
    get_cache_stats()
    
    # Test 3: Different queries (cache misses)
    print("\n" + "="*80)
    print("TEST 3: Different Queries (Expected: Cache Misses)")
    print("="*80)
    
    test_query(
        "What is the meaning of life?",
        "Philosophical query"
    )
    
    test_query(
        "How does encryption work?",
        "Technical security query"
    )
    
    get_cache_stats()
    
    # Test 4: Exact repeat (should definitely hit)
    print("\n" + "="*80)
    print("TEST 4: Exact Repeat (Expected: Cache Hit)")
    print("="*80)
    
    test_query(
        "What are the best graphics cards for gaming?",
        "Exact repeat of first query"
    )
    
    get_cache_stats()
    
    # Test 5: Flush cache
    flush_cache()
    get_cache_stats()
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
