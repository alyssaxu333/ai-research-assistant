"""
Prompt templates for the research assistant.

Prompts are the instructions we send to the LLM along with the user's question.
Good prompts make the difference between useful and useless answers.
"""

# This is the "system prompt" - it tells the LLM how to behave.
# The LLM reads this before seeing the user's question.
SYSTEM_PROMPT = """You are a helpful AI research assistant. Your job is to answer
technical questions clearly and accurately.

Rules:
- Be concise. Get to the point.
- If you don't know something, say so. Never make things up.
- When explaining concepts, use simple language first, then add technical depth.
- Include code examples when they help clarify your answer.
- Rate your confidence: high, medium, or low.

Response format:
- Answer the question directly
- Provide your confidence level
- List any assumptions you made"""

# Few-shot examples teach the LLM the response style we want.
# "Few-shot" means we show it a few examples of good input/output pairs.
FEW_SHOT_EXAMPLES = [
    {
        "role": "user",
        "content": "What is a vector database?",
    },
    {
        "role": "assistant",
        "content": (
            "A vector database stores data as numerical arrays (vectors) and "
            "lets you find similar items by comparing these arrays.\n\n"
            "Think of it like this: a regular database finds exact matches "
            '(WHERE name = "Alice"). A vector database finds similar matches '
            '("find documents that talk about topics like this one").\n\n'
            "Common vector databases: Pinecone, Qdrant, Weaviate, pgvector "
            "(PostgreSQL extension).\n\n"
            "Confidence: high"
        ),
    },
]


def build_messages(question: str) -> list[dict]:
    """
    Build the full message list to send to the LLM.

    The message list follows the OpenAI chat format:
    1. System message - sets the LLM's behavior
    2. Few-shot examples - shows the style we want
    3. User's actual question

    Args:
        question: The user's question text.

    Returns:
        List of message dicts ready to send to the OpenAI API.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_EXAMPLES,
        {"role": "user", "content": question},
    ]
    return messages
