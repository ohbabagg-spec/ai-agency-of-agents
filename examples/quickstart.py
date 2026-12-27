"""Minimal quickstart example for ai-agency-of-agents."""

from ai_agency import MockLLMProvider, create_default_agency, default_software_tasks


def main() -> None:
    goal = "Build a developer-friendly CLI that audits README quality"
    provider = MockLLMProvider()
    agency = create_default_agency(provider)
    tasks = default_software_tasks(goal)

    report = agency.run(goal=goal, tasks=tasks)
    print(report.to_markdown())


if __name__ == "__main__":
    main()
