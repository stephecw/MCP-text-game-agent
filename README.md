# Reliable MCP Agent for Zork-Style Text Adventures

This repository contains a **reliable LLM agent** designed to play **Zork-style interactive fiction** (text adventures), built around the **MCP (Model Context Protocol)** pattern.

The goal is not just to “make the model play”, but to make it play **consistently**, with:
- a **game exposed as a clean API** (via an MCP server),
- an agent that uses a **constrained, safe ReAct-style loop**,
- an approach that is **debuggable**, **testable**, and easier to evaluate than a monolithic prompt.

> For the full reasoning, design decisions, and implementation details, see **[`explanations.md`](./explanations.md)**.

# What’s inside

- **`mcp_server.py`** — MCP server that turns a text adventure into a set of callable tools.
- **`agent.py`** — the agent logic (ReAct-style), constrained to use tools safely and reliably.
- **`app.py`** — entry point / simple runner to launch the system.
- **`requirements.txt`** — dependencies.
- **`explanations.md`** — deep-dive write-up (recommended if you want the “why” and the full methodology).

# Big picture

## Part 1 — The MCP Server: turning the game into a usable API
Instead of feeding raw game text and hoping the model behaves, the game is wrapped behind an **MCP server** that exposes **structured tools**.

This makes the environment:
- more **observable** (clear tool inputs/outputs),
- more **controllable** (the agent can only act through allowed actions),
- easier to **evaluate** (you can log tool calls and state transitions).

In practice, the server acts like a bridge:  
**Text game → tool-based API → agent**
## Part 2 — The Agent: ReAct, but constrained and safe
The agent follows a ReAct-like pattern (think → act → observe), but with strong constraints:
- it must use the MCP tools to interact with the world,
- it avoids “freeform guessing” when tool calls can provide reliable state,
- it’s designed to reduce failure modes common in text-game agents:
  hallucinated actions, invalid commands, wasted moves, and inconsistent navigation.

Concretely, the agent relies on **a mix of LLM calls and non-LLM components**, including:
- **A summarization LLM** to compress and maintain a reliable memory of what happened so far,
- **A planning LLM** to propose a short, goal-oriented plan from the current state,
- **An action-decision LLM** to select the next tool call / command to execute (grounded in the MCP tool outputs),
- **Deterministic guardrails and parsing/validation logic** to keep outputs structured and safe,
- **State tracking and logging** so behavior is debuggable and repeatable.

This keeps the agent **useful under uncertainty** while staying **safe and grounded** in tool outputs, while making the overall behavior modular and easier to evaluate.

## What you get from this approach

- **Reliability**: fewer invalid actions and less “random wandering”.
- **Transparency**: the agent’s behavior is inspectable through tool logs.
- **Modularity**: server (environment API) and agent (policy) can evolve independently.
- **Easier evaluation**: you can measure tool usage, wasted moves, task success, etc.

## Potential improvements

One concrete next step to boost reliability:

### Navigation tool (go_to(location))

Add a dedicated navigation tool that uses a transition graph and a search algorithm (e.g. BFS) to automatically compute a valid sequence of moves from the current location to a target location.

Why it matters:
	•	reduces wasted moves,
	•	avoids the LLM “guessing” paths,
	•	makes exploration and backtracking much more reliable.

This would turn navigation into a deterministic capability instead of a language-only behavior.

# Read the full explanation

If you want the full breakdown of:
- how the MCP server is structured,
- how the constrained ReAct loop is designed,
- what was tested and why,
- trade-offs and lessons learned,

Go to **[`explanations.md`](./explanations.md)**.
