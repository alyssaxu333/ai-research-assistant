"""
RAG pipeline - ties together loading, chunking, indexing, and retrieval.

This is the main interface for the RAG system. It:
1. Loads documents from a directory
2. Chunks them into smaller pieces
3. Indexes chunks in the vector store
4. Answers questions by retrieving relevant chunks first

The key idea: instead of asking the LLM a question cold (Phase 1),
we first find relevant document chunks, then include them in the prompt
so the LLM has actual source material to work with.
"""

from openai import OpenAI

from app.config import settings
from app.models import AskResponse, TokenUsage
from app.rag.chunker import chunk_document
from app.rag.loader import load_documents
from app.rag.vectorstore import VectorStore

# Prompt template for RAG answers.
# {context} gets replaced with the retrieved chunks.
# {question} gets replaced with the user's question.
RAG_SYSTEM_PROMPT = """You are a helpful AI research assistant. Answer the question
based on the provided context documents. Follow these rules:

- Only use information from the provided context
- If the context doesn't contain enough information to answer, say so
- Cite which source document(s) you used in your answer
- Be concise and direct
- Rate your confidence: high, medium, or low

Context:
{context}"""


class RAGPipeline:
    """
    The complete RAG pipeline.

    Usage:
        rag = RAGPipeline()
        rag.ingest("docs/")           # load and index documents
        response = rag.query("What is RAG?")  # ask a question
    """

    def __init__(self):
        self.vector_store = VectorStore()
        self.chunk_count = 0
        self.doc_count = 0

    def ingest(
        self,
        docs_dir: str = "docs",
        strategy: str = "semantic",
    ) -> dict:
        """
        Load, chunk, and index all documents from a directory.

        Args:
            docs_dir: Path to the documents directory.
            strategy: Chunking strategy - "semantic" or "fixed".

        Returns:
            Dict with ingestion stats (doc count, chunk count).
        """
        documents = load_documents(docs_dir)
        self.doc_count = len(documents)

        all_chunks = []
        for doc in documents:
            chunks = chunk_document(doc, strategy=strategy)
            all_chunks.extend(chunks)

        self.vector_store.add_chunks(all_chunks)
        self.chunk_count = len(all_chunks)

        return {
            "documents": self.doc_count,
            "chunks": self.chunk_count,
            "strategy": strategy,
        }

    def query(self, question: str, top_k: int = 3) -> AskResponse:
        """
        Answer a question using RAG.

        Steps:
        1. Search the vector store for relevant chunks
        2. Build a prompt with the chunks as context
        3. Send to the LLM
        4. Return structured response with sources

        Args:
            question: The user's question.
            top_k: Number of chunks to retrieve (default 3).

        Returns:
            AskResponse with answer, confidence, model, and usage.
        """
        # Step 1: retrieve relevant chunks
        results = self.vector_store.search(question, top_k=top_k)

        # Step 2: build the context string from retrieved chunks
        context_parts = []
        for r in results:
            context_parts.append(f"[Source: {r['source']}]\n{r['text']}")
        context = "\n\n---\n\n".join(context_parts)

        # Step 3: build messages and call LLM
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.model,
            messages=messages,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )

        answer_text = response.choices[0].message.content
        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )

        # Parse confidence from answer
        import re

        match = re.search(r"confidence:\s*(high|medium|low)", answer_text, re.IGNORECASE)
        confidence = match.group(1).lower() if match else "unknown"

        return AskResponse(
            answer=answer_text,
            confidence=confidence,
            model=response.model,
            usage=usage,
        )
