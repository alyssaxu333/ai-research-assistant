# AI Research Assistant

AI-powered research assistant that answers technical questions with structured, sourced responses. Built to learn the core skills needed for AI engineer roles: RAG, agents, evaluation, and production deployment.

## What it does

Two modes of answering questions:

1. Direct LLM mode - sends your question to the LLM (fast, but relies on training data)
2. RAG mode - finds relevant documents first, then answers based on those sources (grounded, with citations)

### RAG mode example

```bash
# Step 1: index your documents
curl -X POST "http://localhost:8000/ingest?strategy=semantic"

# Step 2: ask a question with RAG
curl -X POST "http://localhost:8000/ask?use_rag=true" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in AI?"}'
```

Response includes the answer grounded in your documents, source citations, confidence level, and token usage.

## Quick start

1. Clone and install:

```bash
git clone https://github.com/alyssaxu333/ai-research-assistant.git
cd ai-research-assistant
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

2. Add your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and add your key
```

3. Run the server:

```bash
uvicorn app.main:app --reload
```

4. Open http://localhost:8000/docs for interactive API docs.

## Run tests

```bash
pytest -v
```

## Project structure

```
app/
  main.py          - FastAPI app and endpoints (/ask, /ingest, /health)
  llm.py           - LLM API client (OpenAI and Anthropic)
  models.py        - Request/response data models
  prompts.py       - Prompt templates and few-shot examples
  config.py        - Settings loaded from .env
  rag/
    loader.py      - Document loading (markdown, PDF)
    chunker.py     - Text chunking (fixed-size and semantic)
    vectorstore.py - FAISS vector store for similarity search
    pipeline.py    - RAG pipeline tying it all together
docs/              - Sample documents to search over
tests/             - 35 tests covering all components
```

## Roadmap

This project is built in phases, each adding a key AI engineering skill:

- [x] Phase 1: LLM API integration, structured output, prompt engineering, CI/CD
- [x] Phase 2: RAG pipeline (document ingestion, chunking, FAISS vector search)
- [ ] Phase 3: Evaluation harness (golden dataset, LLM-as-judge, retrieval metrics)
- [ ] Phase 4: Agent with tool use (multi-step research, guardrails, trace logging)
- [ ] Phase 5: Production deployment (Docker, monitoring, cost optimization, model routing)

## Skills covered

- Python, FastAPI, Pydantic
- OpenAI API (chat completions + embeddings)
- Prompt engineering, few-shot examples
- RAG: document ingestion, chunking strategies, vector search with FAISS
- Unit testing with pytest (35 tests)
- GitHub Actions CI
