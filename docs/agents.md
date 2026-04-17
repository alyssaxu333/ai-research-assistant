# AI Agents

An AI agent is a system that uses an LLM to decide what actions to take, executes those actions using tools, observes the results, and repeats until the task is complete.

## The Agent Loop

The core pattern of an agent is a loop:

1. Think: the LLM analyzes the current state and decides what to do next
2. Act: the agent calls a tool (search, API call, code execution, etc.)
3. Observe: the agent reads the tool's output
4. Repeat until the task is done or a limit is reached

This is sometimes called the ReAct pattern (Reasoning + Acting).

## Tools

Tools are functions the agent can call. Common tools include:
- Web search: find information online
- Database queries: look up structured data
- Code execution: run Python code to compute something
- API calls: interact with external services
- File operations: read or write files

Each tool has a name, description, and input schema. The LLM reads these descriptions to decide which tool to use.

## Guardrails

Agents need safety limits:
- Maximum steps: prevent infinite loops (e.g., stop after 10 steps)
- Timeout: kill long-running agents (e.g., 60 second limit)
- Cost limits: cap token usage per request
- Tool restrictions: limit which tools the agent can use
- Human-in-the-loop: require approval for dangerous actions

## Agent Frameworks

- LangGraph: graph-based agent workflows, good for complex multi-step processes
- CrewAI: multi-agent collaboration, each agent has a specific role
- AutoGen: conversational agents that talk to each other
- Build your own: for simple agents, a while loop with tool calling is enough

## Single Agent vs Multi-Agent

Single agent: one LLM handles everything. Simple, but limited.

Multi-agent: multiple specialized LLMs collaborate. Examples:
- Researcher agent finds information, Writer agent creates the report
- Planner agent breaks down tasks, Worker agents execute them
- Reviewer agent checks quality of other agents' output

Multi-agent adds complexity but allows specialization and parallel work.

## When to Use Agents vs RAG

Use RAG when: the user has a question and the answer exists in your documents.
Use agents when: the task requires multiple steps, tool use, or decision-making.
Use both: agent uses RAG as one of its tools for information retrieval.
