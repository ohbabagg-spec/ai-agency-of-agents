"""Unit tests for ai-agency-of-agents (zero external dependencies)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai_agency import (
    Agency,
    Agent,
    LLMResponse,
    Message,
    MockLLMProvider,
    Task,
    create_content_agency,
    create_default_agency,
    create_default_tools,
    default_content_tasks,
    default_software_tasks,
)
from ai_agency.tools import json_validator, safe_calculate, word_count


class _ToolCallingProvider:
    """Fake provider that triggers one tool call before producing final text."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="TOOL_CALL: calculator(6 * 7)",
                model="fake-tool-model",
                provider="fake",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        return LLMResponse(
            content=f"Final answer received: {messages[-1].content}",
            model="fake-tool-model",
            provider="fake",
            usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        )


class ToolsTest(unittest.TestCase):
    def test_safe_calculate(self) -> None:
        self.assertEqual(safe_calculate("2 + 3 * (4 - 1)"), "11")
        self.assertEqual(safe_calculate("-5 + 2"), "-3")
        with self.assertRaises(ValueError):
            safe_calculate("2 ** 1000")
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('ls')")

    def test_word_count(self) -> None:
        self.assertEqual(word_count("hello world\nsecond line"), "words=4, lines=2, chars=23")

    def test_json_validator(self) -> None:
        self.assertIn("VALID JSON", json_validator('{"ok": true}'))
        self.assertIn("INVALID JSON", json_validator("{bad json"))


class AgencyTest(unittest.TestCase):
    def test_default_software_agency_pipeline(self) -> None:
        provider = MockLLMProvider()
        agency = create_default_agency(provider)
        goal = "Build an AI documentation assistant"
        report = agency.run(goal=goal, tasks=default_software_tasks(goal))

        self.assertEqual(len(report.results), 4)
        self.assertEqual(provider.call_count, 4)
        self.assertGreater(report.total_tokens, 0)
        self.assertIn("Software Delivery Agency", report.to_markdown())

        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["goal"], goal)

        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "out.md"
            report.save(md_path)
            self.assertTrue(md_path.exists())
            self.assertIn("Researcher", md_path.read_text(encoding="utf-8"))

    def test_content_agency_pipeline(self) -> None:
        agency = create_content_agency(MockLLMProvider())
        report = agency.run(goal="Launch a CLI tool", tasks=default_content_tasks("Launch a CLI tool"))
        self.assertEqual([r.agent_name for r in report.results], ["Researcher", "Strategist", "Copywriter", "Reviewer"])

    def test_tool_call_roundtrip(self) -> None:
        agent = Agent(
            name="MathBot",
            role="Calculator Specialist",
            goal="Solve arithmetic accurately.",
            allowed_tools=("calculator",),
        )
        agency = Agency(
            name="Tool Test Agency",
            agents=[agent],
            provider=_ToolCallingProvider(),
            tools=create_default_tools(),
        )
        report = agency.run(
            goal="Multiply six and seven",
            tasks=[Task(description="Compute 6 * 7", expected_output="42", agent_name="MathBot")],
        )
        self.assertEqual(report.results[0].tools_used, ["calculator"])
        self.assertIn("42", report.results[0].output)
        self.assertEqual(report.total_tokens, 35)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            Agency(name="Empty", agents=[], provider=MockLLMProvider())

        agent = Agent(name="Solo", role="Worker", goal="Do work.")
        agency = Agency(name="Solo Agency", agents=[agent], provider=MockLLMProvider())
        with self.assertRaises(KeyError):
            agency.run(
                goal="Test missing agent",
                tasks=[Task(description="Run", expected_output="Done", agent_name="Ghost")],
            )


if __name__ == "__main__":
    unittest.main()
