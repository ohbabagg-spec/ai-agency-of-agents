"""Core multi-agent orchestration engine."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .llm import LLMProvider, Message
from .tools import ToolRegistry

_TOOL_CALL_RE = re.compile(r"TOOL_CALL:\s*([a-zA-Z0-9_-]+)\s*\((.*)\)", re.DOTALL)


@dataclass(frozen=True)
class Agent:
    """Represents a specialized member of an AI agency."""

    name: str
    role: str
    goal: str
    backstory: str = ""
    allowed_tools: tuple[str, ...] = ()
    temperature: float | None = None

    def build_system_prompt(self, tool_descriptions: str = "None") -> str:
        parts = [
            f"You are {self.name}, serving as {self.role}.",
            f"Your primary goal: {self.goal}",
        ]
        if self.backstory:
            parts.append(f"Background: {self.backstory}")
        if self.allowed_tools:
            parts.append(
                "Available tools:\n"
                f"{tool_descriptions}\n"
                "To invoke a tool, reply with a single line formatted as: "
                "TOOL_CALL: tool_name(argument)"
            )
        parts.append("Deliver clear, structured, actionable Markdown output.")
        return "\n\n".join(parts)


@dataclass(frozen=True)
class Task:
    """A unit of work assigned to a specific agent."""

    description: str
    expected_output: str
    agent_name: str
    context_from: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgencyConfig:
    """Runtime settings for an Agency execution."""

    temperature: float = 0.3
    max_tokens: int = 1024
    max_tool_rounds: int = 2
    max_retries: int = 1


@dataclass
class TaskResult:
    """Execution result for a single agent task."""

    agent_name: str
    role: str
    task_description: str
    output: str
    model: str
    provider: str
    duration_seconds: float
    usage: dict[str, int] = field(default_factory=dict)
    tools_used: list[str] = field(default_factory=list)


@dataclass
class RunReport:
    """Full structured output of an Agency run."""

    agency_name: str
    goal: str
    created_at: str
    results: list[TaskResult]
    total_duration_seconds: float
    total_tokens: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        lines = [
            f"# {self.agency_name} — Run Report",
            "",
            f"- **Goal:** {self.goal}",
            f"- **Created (UTC):** {self.created_at}",
            f"- **Total Duration:** {self.total_duration_seconds:.2f}s",
            f"- **Total Tokens:** {self.total_tokens}",
            "",
            "---",
            "",
        ]
        for index, result in enumerate(self.results, start=1):
            lines.extend(
                [
                    f"## {index}. {result.agent_name} ({result.role})",
                    "",
                    f"> **Task:** {result.task_description}",
                    "",
                    result.output.strip(),
                    "",
                    f"*Model: `{result.model}` · Provider: `{result.provider}` · "
                    f"Duration: `{result.duration_seconds:.2f}s`*",
                    "",
                    "---",
                    "",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_json() if target.suffix.lower() == ".json" else self.to_markdown()
        target.write_text(content, encoding="utf-8")
        return target


class Agency:
    """Coordinates a team of Agents executing sequential tasks toward a goal."""

    def __init__(
        self,
        *,
        name: str,
        agents: list[Agent],
        provider: LLMProvider,
        tools: ToolRegistry | None = None,
        config: AgencyConfig | None = None,
        on_step: Callable[[TaskResult], None] | None = None,
    ) -> None:
        if not agents:
            raise ValueError("Agency requires at least one agent.")
        self.name = name
        self.agents: dict[str, Agent] = {}
        for agent in agents:
            if agent.name in self.agents:
                raise ValueError(f"Duplicate agent name: '{agent.name}'")
            self.agents[agent.name] = agent
        self.provider = provider
        self.tools = tools or ToolRegistry()
        self.config = config or AgencyConfig()
        self.on_step = on_step

    def run(self, goal: str, tasks: list[Task]) -> RunReport:
        """Execute all tasks in order, passing upstream context between agents."""
        if not tasks:
            raise ValueError("Agency.run requires at least one task.")

        started = time.perf_counter()
        outputs_by_agent: dict[str, str] = {}
        results: list[TaskResult] = []

        for task in tasks:
            agent = self.agents.get(task.agent_name)
            if agent is None:
                available = ", ".join(self.agents)
                raise KeyError(f"Unknown agent '{task.agent_name}'. Available: {available}")

            context_blocks = self._build_context(task, outputs_by_agent)
            result = self._execute_task(goal=goal, agent=agent, task=task, context=context_blocks)
            outputs_by_agent[agent.name] = result.output
            results.append(result)
            if self.on_step is not None:
                self.on_step(result)

        total_duration = time.perf_counter() - started
        total_tokens = sum(r.usage.get("total_tokens", 0) for r in results)
        return RunReport(
            agency_name=self.name,
            goal=goal,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            results=results,
            total_duration_seconds=total_duration,
            total_tokens=total_tokens,
        )

    def _build_context(self, task: Task, outputs_by_agent: dict[str, str]) -> str:
        if task.context_from:
            selected = [
                (name, outputs_by_agent[name])
                for name in task.context_from
                if name in outputs_by_agent
            ]
        else:
            selected = list(outputs_by_agent.items())

        if not selected:
            return "None yet — you are starting the workflow."
        return "\n\n".join(f"### Output from {name}\n{output}" for name, output in selected)

    def _execute_task(self, *, goal: str, agent: Agent, task: Task, context: str) -> TaskResult:
        step_started = time.perf_counter()
        tool_subset = ToolRegistry(
            [tool for tool in self.tools.list_tools() if tool.name in agent.allowed_tools]
        )
        messages = [
            Message(role="system", content=agent.build_system_prompt(tool_subset.describe())),
            Message(
                role="user",
                content=(
                    f"Overall goal: {goal}\n\n"
                    f"Your task: {task.description}\n\n"
                    f"Expected output: {task.expected_output}\n\n"
                    f"Upstream context:\n{context}"
                ),
            ),
        ]

        temperature = agent.temperature if agent.temperature is not None else self.config.temperature
        tools_used: list[str] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        last_model = "unknown"
        last_provider = "unknown"
        final_output = ""

        for _ in range(self.config.max_tool_rounds + 1):
            response = self._call_with_retry(messages, temperature=temperature)
            last_model = response.model
            last_provider = response.provider
            for key in usage_totals:
                usage_totals[key] += response.usage.get(key, 0)

            tool_match = _TOOL_CALL_RE.search(response.content)
            if not tool_match or not agent.allowed_tools:
                final_output = response.content
                break

            tool_name = tool_match.group(1).strip()
            tool_arg = tool_match.group(2).strip().strip("\"'")
            if tool_name not in agent.allowed_tools or tool_subset.get(tool_name) is None:
                final_output = response.content
                break

            tool_output = tool_subset.execute(tool_name, tool_arg)
            tools_used.append(tool_name)
            messages.append(Message(role="assistant", content=response.content))
            messages.append(Message(role="user", content=f"Tool result for {tool_name}: {tool_output}"))
        else:
            final_output = response.content

        return TaskResult(
            agent_name=agent.name,
            role=agent.role,
            task_description=task.description,
            output=final_output,
            model=last_model,
            provider=last_provider,
            duration_seconds=time.perf_counter() - step_started,
            usage=usage_totals,
            tools_used=tools_used,
        )

    def _call_with_retry(self, messages: list[Message], *, temperature: float):
        attempts = self.config.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return self.provider.generate(
                    messages,
                    temperature=temperature,
                    max_tokens=self.config.max_tokens,
                )
            except Exception as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(0.5 * (attempt + 1))
        assert last_error is not None
        raise last_error
