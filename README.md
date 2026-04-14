# AI Research Assistant

AI-powered research assistant that answers technical questions with structured, sourced responses. Built to learn the core skills needed for AI engineer roles: RAG, agents, evaluation, and production deployment.

## What it does

Send a question, get back a structured answer with confidence level and token usage tracking.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in AI?"}'
```

Response:

```json
{
  "answer": "RAG stands for Retrieval-Augmented Generation...",
  "confidence": "high",
  "model": "gpt-4o-mini",
  "usage": {
    "prompt_tokens": 150,
    "completion_tokens": 80,
    "total_tokens": 230
  }
}
```

## Quick start

1. Clone and install:

```bash
git clone https://github.com/YOUR_USERNAME/ai-research-assistant.git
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
  main.py      - FastAPI app and endpoints
  llm.py       - OpenAI API client
  models.py    - Request/response data models
  prompts.py   - Prompt templates and few-shot examples
  config.py    - Settings loaded from .env
tests/
  test_api.py      - API endpoint tests
  test_llm.py      - LLM client tests
  test_models.py   - Data model tests
  test_prompts.py  - Prompt building tests
```

## Roadmap

This project is built in phases, each adding a key AI engineering skill:

- [x] Phase 1: LLM API integration, structured output, prompt engineering, CI/CD
- [ ] Phase 2: RAG pipeline (document ingestion, vector search, hybrid retrieval, reranking)
- [ ] Phase 3: Evaluation harness (golden dataset, LLM-as-judge, retrieval metrics)
- [ ] Phase 4: Agent with tool use (multi-step research, guardrails, trace logging)
- [ ] Phase 5: Production deployment (Docker, monitoring, cost optimization, model routing)

## Skills covered

- Python, FastAPI
- OpenAI API, structured output
- Prompt engineering, few-shot examples
- Pydantic data validation
- Unit testing with pytest
- GitHub Actions CI
