"""Command-line interface for ai-agency-of-agents."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .core import TaskResult
from .llm import LLMProvider, MockLLMProvider, OpenAICompatibleProvider
from .presets import (
    create_content_agency,
    create_default_agency,
    default_content_tasks,
    default_software_tasks,
)

DEFAULT_DEMO_GOAL = "Build a lightweight open-source AI agency that automates project planning"


def _build_provider(provider_name: str, model: str | None) -> LLMProvider:
    if provider_name == "mock":
        return MockLLMProvider(model=model or "mock-agency-v1")
    provider = OpenAICompatibleProvider.from_env()
    if model:
        provider.model = model
    return provider


def _build_agency_and_tasks(preset: str, goal: str, provider: LLMProvider, quiet: bool):
    def _progress(result: TaskResult) -> None:
        if not quiet:
            print(
                f"[{result.agent_name}] completed in {result.duration_seconds:.2f}s "
                f"({result.usage.get('total_tokens', 0)} tokens)",
                file=sys.stderr,
            )

    if preset == "content":
        return create_content_agency(provider, on_step=_progress), default_content_tasks(goal)
    return create_default_agency(provider, on_step=_progress), default_software_tasks(goal)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-agency",
        description="Run a team of specialized AI agents on any goal.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Execute a multi-agent workflow for a goal.")
    run_parser.add_argument("goal", help="High-level goal or brief for the agency.")
    run_parser.add_argument(
        "--preset",
        choices=("software", "content"),
        default="software",
        help="Preset agency team to run (default: software).",
    )
    run_parser.add_argument(
        "--provider",
        choices=("mock", "openai"),
        default=os.getenv("LLM_PROVIDER", "mock"),
        help="LLM provider mode (default: LLM_PROVIDER env var or 'mock').",
    )
    run_parser.add_argument("--model", default=None, help="Override model identifier.")
    run_parser.add_argument(
        "--output",
        default=None,
        help="Optional output path (.md or .json) to save the RunReport.",
    )
    run_parser.add_argument("--quiet", action="store_true", help="Suppress step progress logs.")

    demo_parser = subparsers.add_parser("demo", help="Run the offline demo workflow.")
    demo_parser.add_argument(
        "--preset",
        choices=("software", "content"),
        default="software",
        help="Preset agency team to demo (default: software).",
    )
    demo_parser.add_argument("--output", default=None, help="Optional path (.md or .json) to save output.")

    list_parser = subparsers.add_parser("list-agents", help="List agents in a preset agency.")
    list_parser.add_argument(
        "--preset",
        choices=("software", "content"),
        default="software",
        help="Preset agency team to inspect.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "list-agents":
        agency, _ = _build_agency_and_tasks(args.preset, "", MockLLMProvider(), quiet=True)
        print(f"{agency.name}:")
        for agent in agency.agents.values():
            tools = ", ".join(agent.allowed_tools) if agent.allowed_tools else "none"
            print(f"  - {agent.name} ({agent.role}) | tools: {tools}")
            print(f"    goal: {agent.goal}")
        return 0

    if args.command == "demo":
        provider = MockLLMProvider()
        agency, tasks = _build_agency_and_tasks(args.preset, DEFAULT_DEMO_GOAL, provider, quiet=False)
        report = agency.run(goal=DEFAULT_DEMO_GOAL, tasks=tasks)
    else:
        provider = _build_provider(args.provider, args.model)
        agency, tasks = _build_agency_and_tasks(args.preset, args.goal, provider, quiet=args.quiet)
        report = agency.run(goal=args.goal, tasks=tasks)

    if args.output:
        saved = report.save(args.output)
        print(f"Saved report to {saved}", file=sys.stderr)
    else:
        print(report.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
