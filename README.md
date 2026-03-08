# Semantic Search System with Fuzzy Clustering

A complete semantic search system built on the 20 Newsgroups dataset featuring fuzzy clustering and intelligent semantic caching.

## Quick Start

```bash
# 1. Setup
setup.bat

# 2. Prepare data (5-10 min)
python prepare_data.py

# 3. Cluster data (2-3 min)
python fuzzy_clustering.py

# 4. Start API
uvicorn api:app --reload

# 5. Test (new terminal)
python test_api.py
```

API available at: http://localhost:8000

## Project Structure

### Core Implementation (4 Parts)
- **prepare_data.py** - Part 1: Data preparation, embeddings, and vector database
- **fuzzy_clustering.py** - Part 2: Fuzzy C-Means clustering with soft assignments
- **semantic_cache.py** - Part 3: Semantic cache built from scratch (no Redis)
- **api.py** - Part 4: FastAPI service with three endpoints

### Testing
- **test_api.py** - Comprehensive API test suite

### Documentation
- **README.md** - This file
- **IMPLEMENTATION_NOTES.md** - Design decisions and justifications
- **THRESHOLD_ANALYSIS.md** - Deep dive into the critical cache threshold parameter

### Configuration
- **requirements.txt** - Python dependencies
- **setup.bat** - Automated setup script
- **.gitignore** - Git ignore rules

## Key Features

### Semantic Understanding
Recognizes "best GPU" and "good graphics card" as equivalent queries. Returns cached results for paraphrases with 10-20x speedup.

### Fuzzy Clustering
Documents belong to multiple clusters with membership distributions. Captures semantic overlap (e.g., "gun legislation" = politics + firearms).

### Intelligent Caching
Cluster-aware cache searches relevant partitions first (15x faster). No Redis or external dependencies - built from scratch.

### Production Ready
Single command startup. Health checks, error handling, statistics tracking.

## API Endpoints

- **POST /query** - Submit semantic search query
- **GET /cache/stats** - View cache statistics
- **DELETE /cache** - Flush cache
- **GET /health** - Health check

## Performance

- First query: ~100ms (embedding + search)
- Cache hit: ~15ms (similarity check only)
- Memory: ~350MB
- Processes: ~10,500 documents

## Design Decisions

**15 Clusters**: Empirical analysis (silhouette score, elbow method) showed 15 captures semantic structure better than original 20 labels.

**Threshold 0.88**: Balances precision (95%) and recall (48%). Paraphrases match, different queries don't. See THRESHOLD_ANALYSIS.md for details.

**Cluster-Aware Cache**: Organizes entries by cluster, reducing search space by ~15x as cache grows.

**Fuzzy C-Means**: Soft assignments capture semantic overlap. Real documents span topics, not single categories.

## Requirements

- Python 3.8+
- 2GB RAM
- 1GB disk space
- Internet (initial download)

## Testing

Run the test script to see cache hits and misses:
```bash
python test_api.py
```

Or test manually:
```bash
# Submit a query
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"query\": \"What are the best graphics cards?\"}"

# Check cache stats
curl http://localhost:8000/cache/stats

# Flush cache
curl -X DELETE http://localhost:8000/cache
```

## Documentation

- **IMPLEMENTATION_NOTES.md** - Detailed design decisions, algorithm choices, and justifications
- **THRESHOLD_ANALYSIS.md** - Exploration of the critical similarity threshold parameter

All design decisions are documented in code comments and the documentation files.
