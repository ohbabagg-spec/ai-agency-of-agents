"""Ready-to-use agency presets for software delivery and content launches."""

from __future__ import annotations

from typing import Callable

from .core import Agency, Agent, Task, TaskResult
from .llm import LLMProvider
from .tools import ToolRegistry, create_default_tools


def create_default_agency(
    provider: LLMProvider,
    *,
    tools: ToolRegistry | None = None,
    on_step: Callable[[TaskResult], None] | None = None,
) -> Agency:
    """Create a 4-agent software delivery agency."""
    agents = [
        Agent(
            name="Researcher",
            role="Product & Technical Researcher",
            goal="Clarify user problems, constraints, edge cases, and opportunities.",
            backstory="You synthesize broad goals into concise, evidence-oriented briefs.",
            allowed_tools=("word_count", "extract_bullets"),
        ),
        Agent(
            name="Strategist",
            role="Systems Architect & Delivery Planner",
            goal="Turn research insights into a phased roadmap and simple architecture.",
            backstory="You design pragmatic systems that optimize for clarity and shipping speed.",
            allowed_tools=("calculator",),
        ),
        Agent(
            name="Developer",
            role="Senior Implementation Engineer",
            goal="Translate the plan into concrete modules, APIs, and technical deliverables.",
            backstory="You write modular, maintainable, well-tested code with minimal dependencies.",
            allowed_tools=("json_validator", "calculator"),
        ),
        Agent(
            name="Reviewer",
            role="QA & Security Reviewer",
            goal="Verify completeness, surface risks, and recommend concrete improvements.",
            backstory="You are thorough, constructive, and laser-focused on reliability.",
            allowed_tools=("extract_bullets", "word_count"),
        ),
    ]
    return Agency(
        name="Software Delivery Agency",
        agents=agents,
        provider=provider,
        tools=tools or create_default_tools(),
        on_step=on_step,
    )


def default_software_tasks(goal: str) -> list[Task]:
    """Generate the standard 4-stage task pipeline for software projects."""
    return [
        Task(
            description=f"Research requirements, target users, and risks for: {goal}",
            expected_output="Concise research brief with users, core problem, opportunities, and risks.",
            agent_name="Researcher",
        ),
        Task(
            description="Create a phased MVP architecture and delivery plan from the research brief.",
            expected_output="Numbered milestone plan with key architectural decisions and metrics.",
            agent_name="Strategist",
            context_from=("Researcher",),
        ),
        Task(
            description="Design the implementation blueprint, module structure, and core data flow.",
            expected_output="Engineering breakdown ready for developers to start coding immediately.",
            agent_name="Developer",
            context_from=("Researcher", "Strategist"),
        ),
        Task(
            description="Audit the research, plan, and blueprint for gaps, risks, and quality.",
            expected_output="Structured QA review with strengths, action items, and launch verdict.",
            agent_name="Reviewer",
        ),
    ]


def create_content_agency(
    provider: LLMProvider,
    *,
    tools: ToolRegistry | None = None,
    on_step: Callable[[TaskResult], None] | None = None,
) -> Agency:
    """Create a 4-agent content & launch strategy agency."""
    agents = [
        Agent(
            name="Researcher",
            role="Audience & Trend Researcher",
            goal="Uncover audience pain points, search intent, and positioning angles.",
            backstory="You turn raw market signals into clear audience insights.",
            allowed_tools=("extract_bullets",),
        ),
        Agent(
            name="Strategist",
            role="Content & Launch Strategist",
            goal="Define a focused narrative, channel mix, and rollout timeline.",
            backstory="You specialize in organic growth and high-signal technical launches.",
            allowed_tools=("calculator",),
        ),
        Agent(
            name="Copywriter",
            role="Technical Copywriter",
            goal="Draft crisp, engaging headlines, summaries, and calls to action.",
            backstory="You write clearly with zero fluff and high credibility.",
            allowed_tools=("word_count",),
        ),
        Agent(
            name="Reviewer",
            role="Editorial & Quality Reviewer",
            goal="Ensure voice consistency, clarity, and factual accuracy.",
            backstory="You tighten prose and catch blind spots before publication.",
            allowed_tools=("word_count", "extract_bullets"),
        ),
    ]
    return Agency(
        name="Content Launch Agency",
        agents=agents,
        provider=provider,
        tools=tools or create_default_tools(),
        on_step=on_step,
    )


def default_content_tasks(goal: str) -> list[Task]:
    """Generate the standard 4-stage task pipeline for content launches."""
    return [
        Task(
            description=f"Research audience motivations and positioning angles for: {goal}",
            expected_output="Audience profile, pain points, and differentiation bullets.",
            agent_name="Researcher",
        ),
        Task(
            description="Plan the launch narrative, channels, and content calendar.",
            expected_output="Phased launch strategy with success metrics.",
            agent_name="Strategist",
            context_from=("Researcher",),
        ),
        Task(
            description="Draft headline, concise product summary, and call to action.",
            expected_output="Ready-to-publish launch copy in Markdown.",
            agent_name="Copywriter",
            context_from=("Researcher", "Strategist"),
        ),
        Task(
            description="Review the draft for clarity, accuracy, and conversion strength.",
            expected_output="Editorial feedback and final launch verdict.",
            agent_name="Reviewer",
        ),
    ]
