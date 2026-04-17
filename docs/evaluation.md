# Evaluation for AI Systems

Evaluation is how you measure whether your AI system actually works. Without evaluation, you're guessing. With it, you can prove improvement and catch regressions.

## Why Evaluation Matters

"Unsuccessful LLM products almost always share a common root cause: a failure to create robust evaluation systems."

Evaluation lets you:
- Compare different approaches (chunking strategies, models, prompts)
- Catch problems before they reach users
- Prove to stakeholders that the system works
- Track quality over time

## Types of Evaluation

### Retrieval Evaluation

Measures whether you're finding the right documents. Key metrics:

- Precision@k: of the top k results, how many are relevant?
- Recall@k: of all relevant documents, how many did we find in the top k?
- MRR (Mean Reciprocal Rank): how high is the first relevant result?

Example: if you retrieve 5 chunks and 3 are relevant, precision@5 = 60%.

### Answer Evaluation

Measures whether the generated answer is good. Methods:

- Exact match: does the answer match the expected answer exactly? (too strict for most cases)
- LLM-as-judge: use another LLM to score the answer on criteria like relevance, faithfulness, and completeness
- Human evaluation: gold standard but slow and expensive

### Hallucination Detection

Check whether the answer is grounded in the retrieved documents. If the LLM says something that isn't supported by any retrieved chunk, that's a hallucination.

Methods:
- Compare answer claims against source documents
- Use an LLM to check: "Is this claim supported by these documents?"
- Track hallucination rate over time

## Golden Datasets

A golden dataset is a curated set of question-answer pairs with known correct answers and source documents. This is your ground truth for evaluation.

Building a golden dataset:
1. Collect 50+ real questions users would ask
2. For each question, identify which document chunks contain the answer
3. Write the expected answer
4. Use this to measure precision, recall, and answer quality

## Cost Tracking

Every LLM call costs money. Track:
- Tokens per request (prompt + completion)
- Cost per query
- Monthly projected cost at different usage levels
- Cost comparison between models (GPT-4o vs GPT-4o-mini)

## Evaluation Frameworks

- Ragas: popular framework for RAG evaluation
- DeepEval: comprehensive LLM evaluation toolkit
- Custom scripts: for simple metrics, a Python script is often enough
