# FastAPI

FastAPI is a modern Python web framework for building APIs. It's fast, easy to use, and generates interactive documentation automatically.

## Why FastAPI

- Automatic request validation using Pydantic models
- Auto-generated interactive docs at /docs (Swagger UI)
- Built-in support for async/await
- Type hints everywhere - your editor gives you autocomplete
- Very fast performance (built on Starlette and Uvicorn)

## Core Concepts

### Routes and Endpoints

A route maps a URL path to a Python function:

```python
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask_question(request: AskRequest):
    return ask(request.question)
```

GET is for reading data. POST is for sending data. The decorator (@app.get, @app.post) tells FastAPI which HTTP method and path to use.

### Request Validation

FastAPI uses Pydantic models to validate incoming data:

```python
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
```

If someone sends invalid data, FastAPI automatically returns a 422 error with details about what went wrong. You never write validation code yourself.

### Response Models

The response_model parameter tells FastAPI the shape of your response:

```python
@app.post("/ask", response_model=AskResponse)
```

This validates your output and generates response documentation.

### Dependency Injection

FastAPI can inject shared resources (database connections, settings, auth) into your endpoint functions. This keeps your code clean and testable.

## Running FastAPI

```bash
uvicorn app.main:app --reload
```

- app.main:app means "look in app/main.py for the variable called app"
- --reload means "restart the server when code changes" (development only)

## Testing

Use TestClient to test endpoints without running a real server:

```python
from fastapi.testclient import TestClient
client = TestClient(app)
response = client.get("/health")
assert response.status_code == 200
```
