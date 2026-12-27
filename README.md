# AI Agency of Agents

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Core Dependencies](https://img.shields.io/badge/dependencies-zero%20required-blue)](#installation)

A clean, lightweight, **zero-dependency Python framework** for orchestrating a team of specialized AI agents that collaborate to turn high-level goals into structured deliverables.

Run it **offline immediately** using the built-in mock provider, or connect **any OpenAI-compatible API** (OpenAI, Groq, OpenRouter, Together, Ollama, LM Studio, or vLLM) with two environment variables.

---

## Architecture

```mermaid
flowchart LR
    U["Goal / Brief"] --> O["Agency Orchestrator"]
    O --> A1["Researcher"]
    A1 -->|findings| A2["Strategist"]
    A2 -->|plan| A3["Developer"]
    A3 -->|solution| A4["Reviewer"]
    A4 --> R["RunReport (Markdown / JSON)"]
    T["ToolRegistry"] -.-> A1
    T -.-> A3
    P["LLMProvider (Mock / OpenAI-Compatible)"] -.-> O
```

Each agent receives:
- Its own **role**, **goal**, **backstory**, and **output instructions**
- Shared **upstream context** produced by previous agents in the workflow
- Optional **safe built-in or custom tools**

---

## Features

- **Zero required dependencies** — core engine, CLI, tests, and OpenAI-compatible HTTP client use only the Python standard library.
- **Instant offline demo mode** — explore full multi-agent handoffs without an API key using `MockLLMProvider`.
- **Bring your own LLM** — point `OPENAI_BASE_URL` and `OPENAI_API_KEY` at OpenAI, Groq, OpenRouter, Ollama, LM Studio, or any `/chat/completions`-compatible endpoint.
- **Preset agencies included** — ready-to-use `software` (`Researcher → Strategist → Developer → Reviewer`) and `content` (`Researcher → Strategist → Copywriter → Reviewer`) teams.
- **Safe tool system** — register custom Python tools plus built-ins (`calculator` with safe AST evaluation, `word_count`, `extract_bullets`, `json_validator`).
- **Exportable run reports** — save structured transcripts as **Markdown** or **JSON**.
- **Built-in CLI** — run workflows right from your terminal with `ai-agency`.

---

## Installation

Clone the repository and install in editable mode (Python 3.10+):

```bash
git clone https://github.com/ohbabagg-spec/ai-agency-of-agents.git
cd ai-agency-of-agents
pip install -e .
```

Or run directly from source without installing:

```bash
PYTHONPATH=src python -m ai_agency.cli demo
```

---

## Quickstart

### 1. Run the offline demo (no API key required)

```bash
ai-agency demo
```

Run with your own goal and save the report as Markdown:

```bash
ai-agency run "Design a SaaS onboarding assistant for developer tools" --preset software --output report.md
```

List the agents in a preset team:

```bash
ai-agency list-agents --preset content
```

### 2. Connect a real LLM provider

Copy `.env.example` and export your environment variables:

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY=your_api_key_here
export OPENAI_BASE_URL=https://api.openai.com/v1   # or Groq / OpenRouter / http://localhost:11434/v1 (Ollama)
export OPENAI_MODEL=gpt-4o-mini

ai-agency run "Create a launch plan for an open-source CLI tool" --provider openai --preset content
```

### 3. Build a custom agency in Python

```python
from ai_agency import Agency, Agent, MockLLMProvider, Task, create_default_tools

provider = MockLLMProvider()  # Swap with OpenAICompatibleProvider.from_env()
tools = create_default_tools()

researcher = Agent(
    name="Researcher",
    role="Market & Technical Analyst",
    goal="Identify key requirements, constraints, and opportunities.",
    backstory="You distill ambiguous requests into clear, structured briefs.",
)

architect = Agent(
    name="Architect",
    role="Lead Systems Architect",
    goal="Design a clean, minimal, scalable architecture.",
    backstory="You prefer simple, maintainable designs over unnecessary complexity.",
)

agency = Agency(
    name="Custom Build Team",
    agents=[researcher, architect],
    provider=provider,
    tools=tools,
)

tasks = [
    Task(
        description="Analyze what a developer needs in a local AI note-taking CLI.",
        expected_output="Bulleted list of core requirements, risks, and success metrics.",
        agent_name="Researcher",
    ),
    Task(
        description="Propose a modular architecture based on the research brief.",
        expected_output="Component breakdown, data flow, and MVP milestone plan.",
        agent_name="Architect",
    ),
]

report = agency.run(goal="Build a local AI note-taking CLI", tasks=tasks)
print(report.to_markdown())
```

---

## Project Structure

```text
ai-agency-of-agents/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── examples/
│   └── quickstart.py
├── src/
│   └── ai_agency/
│       ├── __init__.py
│       ├── cli.py
│       ├── core.py
│       ├── llm.py
│       ├── presets.py
│       └── tools.py
└── tests/
    └── test_agency.py
```

---

## Running Tests

No third-party test runner required:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Configuration

| Environment Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `mock` | Provider mode: `mock` or `openai` |
| `OPENAI_API_KEY` | *(empty)* | API key for OpenAI-compatible endpoints (optional for local Ollama) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for any `/chat/completions` API |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model identifier sent to the provider |
| `AGENT_TEMPERATURE` | `0.3` | Sampling temperature |
| `AGENT_MAX_TOKENS` | `1024` | Max output tokens per agent step |
| `AGENT_TIMEOUT` | `60` | HTTP request timeout in seconds |

---

## Roadmap

- [ ] Parallel task execution with dependency graphs (DAG)
- [ ] Streaming agent output callbacks
- [ ] Memory persistence (SQLite / JSON checkpointing)
- [ ] Structured JSON schema validation on agent outputs
- [ ] Built-in web dashboard viewer for `RunReport` JSON files

---

## Contributing

Contributions are welcome! Feel free to open an issue for bugs or feature ideas, or submit a pull request with tests.

## License

Released under the [MIT License](LICENSE).
