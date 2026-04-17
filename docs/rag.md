# Retrieval-Augmented Generation (RAG)

RAG is a technique that combines information retrieval with text generation. Instead of relying solely on what an LLM learned during training, RAG fetches relevant documents first and includes them in the prompt.

## How RAG Works

The RAG pipeline has two main stages:

1. Indexing: documents are split into chunks, converted to vectors (embeddings), and stored in a vector database.
2. Retrieval and generation: when a user asks a question, the system finds the most similar chunks, passes them to the LLM as context, and the LLM generates an answer based on that context.

## Why RAG Matters

LLMs have a knowledge cutoff date. They don't know about events or documents created after their training. RAG solves this by letting you feed them up-to-date information at query time.

RAG also reduces hallucination. When the LLM has relevant source documents in its context, it's more likely to generate accurate, grounded answers rather than making things up.

## Key Components

### Document Chunking

Documents need to be split into smaller pieces because:
- LLMs have limited context windows
- Smaller chunks lead to more precise retrieval
- Embedding models work better on focused text

Common chunking strategies:
- Fixed-size: split every N characters with some overlap
- Semantic: split at natural boundaries like paragraphs or sections

### Embeddings

Embeddings convert text into numerical vectors (arrays of numbers). Similar text produces similar vectors. This is how we find relevant chunks - we convert the question to a vector and find the chunks whose vectors are closest.

OpenAI's text-embedding-3-small model produces 1536-dimensional vectors. This means each chunk becomes an array of 1536 numbers.

### Vector Databases

Vector databases are optimized for similarity search over embeddings. Popular options:
- FAISS (Facebook AI Similarity Search) - open source, runs locally
- Pinecone - managed cloud service
- Qdrant - open source, runs as a server
- pgvector - PostgreSQL extension

### Retrieval Strategies

- Vector search: find chunks with the most similar embeddings
- Keyword search (BM25): traditional text matching
- Hybrid search: combine both for better results
- Re-ranking: use a cross-encoder model to re-score the top results

## Common Pitfalls

- Chunks too large: retrieval returns irrelevant content mixed with relevant content
- Chunks too small: lose important context
- No overlap between chunks: information at chunk boundaries gets lost
- Not evaluating retrieval quality: you can't improve what you don't measure
