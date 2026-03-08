"""
Part 1: Embedding & Vector Database Setup

Dataset Cleaning Decisions:
1. Remove headers (From, Subject, Organization, etc.) - they add noise and metadata that doesn't reflect semantic content
2. Remove quoted text (lines starting with >) - reduces redundancy from reply chains
3. Remove email addresses and URLs - not semantically meaningful for topic clustering
4. Keep only documents with >50 chars after cleaning - filters out empty/near-empty posts
5. Normalize whitespace but preserve paragraph structure

Embedding Model Choice: sentence-transformers/all-MiniLM-L6-v2
- Fast inference (~3-5x faster than larger models)
- 384 dimensions (good balance of expressiveness vs. memory/speed)
- Trained on semantic similarity tasks, perfect for our use case
- Small enough to run without GPU but accurate enough for meaningful clustering

Vector Store Choice: ChromaDB
- Embedded database (no separate server process needed)
- Native support for metadata filtering
- Efficient cosine similarity search
- Persistent storage with simple API
"""

import re
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import json

def clean_document(text):
    """Clean newsgroup post by removing headers, quotes, and noise."""
    lines = text.split('\n')
    cleaned_lines = []
    
    # Skip header section (lines with key:value pattern at start)
    in_header = True
    for line in lines:
        if in_header:
            # Headers typically have format "Key: Value"
            if ':' in line and line.split(':')[0].strip().replace('-', '').isalnum():
                continue
            else:
                in_header = False
        
        # Skip quoted lines (replies)
        if line.strip().startswith('>'):
            continue
            
        # Remove email addresses
        line = re.sub(r'\S+@\S+', '', line)
        
        # Remove URLs
        line = re.sub(r'http\S+|www\.\S+', '', line)
        
        # Keep the line if it has content
        if line.strip():
            cleaned_lines.append(line.strip())
    
    # Join and normalize whitespace
    cleaned = ' '.join(cleaned_lines)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned

def prepare_corpus():
    """Load, clean, and embed the 20 newsgroups dataset."""
    print("Loading 20 newsgroups dataset...")
    dataset = load_dataset("SetFit/20_newsgroups", split="train")
    
    print(f"Loaded {len(dataset)} documents")
    print("Cleaning documents...")
    
    # Clean and filter documents
    documents = []
    labels = []
    ids = []
    
    for idx, item in enumerate(dataset):
        cleaned = clean_document(item['text'])
        
        # Only keep documents with substantial content (>50 chars)
        if len(cleaned) > 50:
            documents.append(cleaned)
            labels.append(item['label'])
            ids.append(f"doc_{idx}")
    
    print(f"Kept {len(documents)} documents after cleaning (filtered {len(dataset) - len(documents)})")
    
    # Load embedding model
    print("Loading embedding model...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    # Generate embeddings in batches
    print("Generating embeddings...")
    batch_size = 32
    embeddings = []
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=True)
        embeddings.extend(batch_embeddings)
    
    embeddings = np.array(embeddings)
    print(f"Generated embeddings with shape: {embeddings.shape}")
    
    # Initialize ChromaDB
    print("Initializing vector database...")
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Delete existing collection if it exists
    try:
        client.delete_collection("newsgroups")
    except:
        pass
    
    # Create collection
    collection = client.create_collection(
        name="newsgroups",
        metadata={"hnsw:space": "cosine"}
    )
    
    # Add documents to collection in batches
    print("Adding documents to vector database...")
    batch_size = 100
    
    for i in range(0, len(documents), batch_size):
        end_idx = min(i + batch_size, len(documents))
        collection.add(
            embeddings=embeddings[i:end_idx].tolist(),
            documents=documents[i:end_idx],
            metadatas=[{"label": int(labels[j]), "doc_id": ids[j]} for j in range(i, end_idx)],
            ids=ids[i:end_idx]
        )
    
    print(f"Successfully added {len(documents)} documents to vector database")
    
    # Save embeddings and metadata for clustering
    print("Saving embeddings for clustering...")
    np.save("embeddings.npy", embeddings)
    
    with open("metadata.json", "w") as f:
        json.dump({
            "ids": ids,
            "labels": labels,
            "num_docs": len(documents)
        }, f)
    
    print("Data preparation complete!")

if __name__ == "__main__":
    prepare_corpus()
