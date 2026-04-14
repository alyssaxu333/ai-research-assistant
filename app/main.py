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

from fastapi import FastAPI

from app.llm import ask
from app.models import AskRequest, AskResponse

# Create the FastAPI app instance.
# This is what uvicorn looks for when you run: uvicorn app.main:app
app = FastAPI(
    title="AI Research Assistant",
    description="Ask technical questions and get structured answers from an LLM.",
    version="0.1.0",
)


@app.get("/health")
def health():
    """Health check endpoint. Returns OK if the server is running."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Ask the research assistant a question.

    Send a POST request with a JSON body like:
        {"question": "What is RAG in AI?"}

    Returns a structured response with the answer, confidence level,
    which model was used, and how many tokens it cost.
    """
    return ask(request.question)
