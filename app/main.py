"""
FastAPI application - the entry point for the API server.

FastAPI is a web framework for building APIs in Python. It:
- Handles HTTP requests (GET, POST, etc.)
- Validates request/response data using Pydantic models
- Auto-generates API docs at /docs (try it in your browser!)

To run the server:
    uvicorn app.main:app --reload

Then open http://localhost:8000/docs to see the interactive API docs.
"""

from fastapi import FastAPI, HTTPException

from app.llm import ask
from app.models import AskRequest, AskResponse, IngestResponse
from app.rag.pipeline import RAGPipeline

# Create the FastAPI app instance.
app = FastAPI(
    title="AI Research Assistant",
    description="Ask technical questions and get structured answers from an LLM, optionally using RAG for document-grounded responses.",
    version="0.2.0",
)

# RAG pipeline instance - shared across requests.
# None until /ingest is called.
rag_pipeline: RAGPipeline | None = None


@app.get("/health")
def health():
    """Health check endpoint. Returns OK if the server is running."""
    indexed = rag_pipeline.chunk_count if rag_pipeline else 0
    return {"status": "ok", "indexed_chunks": indexed}


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(
    docs_dir: str = "docs",
    strategy: str = "semantic",
):
    """
    Load and index documents for RAG.

    Call this before using /ask with use_rag=true.
    Reads all .md and .pdf files from the docs directory,
    chunks them, and indexes them in the vector store.

    Args:
        docs_dir: Path to the documents directory (default: "docs").
        strategy: Chunking strategy - "semantic" or "fixed" (default: "semantic").
    """
    global rag_pipeline
    rag_pipeline = RAGPipeline()

    try:
        stats = rag_pipeline.ingest(docs_dir=docs_dir, strategy=strategy)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return IngestResponse(**stats)


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest, use_rag: bool = False):
    """
    Ask the research assistant a question.

    Send a POST request with a JSON body like:
        {"question": "What is RAG in AI?"}

    Query params:
        use_rag: If true, retrieves relevant documents first (must call /ingest first).
                 If false (default), uses the LLM directly (Phase 1 behavior).
    """
    if use_rag:
        if rag_pipeline is None:
            raise HTTPException(
                status_code=400,
                detail="No documents indexed. Call POST /ingest first.",
            )
        return rag_pipeline.query(request.question)

    return ask(request.question)
