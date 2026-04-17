"""
Vector store - stores and searches document chunks using FAISS.

This is the heart of RAG. It does two things:
1. Index: convert text chunks to vectors (embeddings) and store them
2. Search: given a question, find the most similar chunks

FAISS (Facebook AI Similarity Search) is a library for fast similarity
search. It compares vectors using distance metrics (we use L2/Euclidean).

The flow:
    text chunk -> OpenAI embedding API -> vector (1536 numbers) -> FAISS index
    question   -> OpenAI embedding API -> vector -> FAISS finds nearest chunks
"""

import numpy as np
import faiss
from openai import OpenAI

from app.config import settings

# OpenAI's embedding model. "small" is cheaper and fast.
# It converts text into a vector of 1536 numbers.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of text strings into embedding vectors.

    Calls the OpenAI embeddings API. Each text becomes a list of 1536 floats.

    Why batch? The API can handle multiple texts in one call, which is
    faster and cheaper than calling it once per text.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors (each is a list of 1536 floats).
    """
    client = OpenAI(api_key=settings.openai_api_key)

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    # The API returns embeddings in the same order as the input texts
    return [item.embedding for item in response.data]


class VectorStore:
    """
    FAISS-based vector store for document chunks.

    Usage:
        store = VectorStore()
        store.add_chunks(chunks)          # index your documents
        results = store.search("query")   # find relevant chunks
    """

    def __init__(self):
        # Create a FAISS index that uses L2 (Euclidean) distance.
        # L2 distance: smaller = more similar.
        self.index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)

        # We store the chunk metadata alongside the index.
        # FAISS only stores vectors, so we keep a parallel list of chunks
        # and match them by position (chunk[0] -> vector[0], etc.)
        self.chunks: list[dict] = []

    def add_chunks(self, chunks: list[dict]) -> None:
        """
        Add document chunks to the vector store.

        Steps:
        1. Extract the text from each chunk
        2. Convert texts to embedding vectors via OpenAI API
        3. Add vectors to the FAISS index
        4. Store chunk metadata for later retrieval

        Args:
            chunks: List of chunk dicts with "text", "source", "chunk_index" keys.
        """
        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]
        embeddings = get_embeddings(texts)

        # Convert to numpy array - FAISS requires float32 numpy arrays
        vectors = np.array(embeddings, dtype=np.float32)

        # Add vectors to the FAISS index
        self.index.add(vectors)

        # Store chunk metadata at matching positions
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Find the most relevant chunks for a query.

        Steps:
        1. Convert the query to an embedding vector
        2. Ask FAISS to find the top_k nearest vectors
        3. Return the corresponding chunk metadata with similarity scores

        Args:
            query: The search query (user's question).
            top_k: How many results to return (default 3).

        Returns:
            List of result dicts with "text", "source", "chunk_index",
            and "score" (lower = more similar) keys.
        """
        if self.index.ntotal == 0:
            return []

        # Embed the query
        query_embedding = get_embeddings([query])[0]
        query_vector = np.array([query_embedding], dtype=np.float32)

        # Search FAISS - returns distances and indices
        # distances: how far each result is from the query (lower = better)
        # indices: positions in self.chunks
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for distance, idx in zip(distances[0], indices[0]):
            # FAISS returns -1 for indices when there aren't enough results
            if idx == -1:
                continue
            result = {
                **self.chunks[idx],
                "score": float(distance),
            }
            results.append(result)

        return results
