"""LLM provider abstractions and zero-dependency implementations."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Message:
    """A single chat message exchanged with an LLM provider."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any LLMProvider."""

    content: str
    model: str
    provider: str
    usage: dict[str, int] = field(default_factory=dict)


class LLMProvider(Protocol):
    """Protocol that custom LLM providers must satisfy."""

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a completion for the given conversation messages."""
        ...


class MockLLMProvider:
    """Deterministic offline provider for demos, local development, and tests."""

    def __init__(self, model: str = "mock-agency-v1") -> None:
        self.model = model
        self.call_count = 0

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.call_count += 1
        system_prompt = " ".join(m.content for m in messages if m.role == "system").lower()
        user_prompt = next((m.content for m in reversed(messages) if m.role == "user"), "")
        goal_line = _extract_field(user_prompt, "overall goal") or "the requested project"

        if "research" in system_prompt or "analyst" in system_prompt:
            content = (
                f"### Research Brief for: {goal_line}\n"
                "- **Target Audience:** Builders, developers, and teams seeking fast, reliable automation.\n"
                "- **Core Problem:** Fragmented manual steps slow delivery and introduce inconsistency.\n"
                "- **Key Opportunities:** Modular workflows, clear handoffs, and measurable quality checks.\n"
                "- **Primary Risks:** Scope creep, ambiguous inputs, and unvalidated outputs."
            )
        elif "strateg" in system_prompt or "planner" in system_prompt or "architect" in system_prompt:
            content = (
                f"### Strategic Plan for: {goal_line}\n"
                "1. **Phase 1 — MVP Foundation:** Define core interfaces, inputs, and happy-path flow.\n"
                "2. **Phase 2 — Core Capabilities:** Implement modular components with clear contracts.\n"
                "3. **Phase 3 — Quality & Rollout:** Add automated checks, documentation, and usage examples.\n"
                "- **Success Metrics:** Setup time under 5 minutes, repeatable output quality, zero silent failures."
            )
        elif "develop" in system_prompt or "engineer" in system_prompt:
            content = (
                f"### Implementation Blueprint for: {goal_line}\n"
                "- **Architecture:** Clean modular package separating orchestration, providers, tools, and CLI.\n"
                "- **Data Flow:** Goal -> Structured Task Queue -> Sequential Agent Handoffs -> RunReport.\n"
                "- **Deliverables:** Core runtime, configuration via environment variables, unit tests, and quickstart.\n"
                "- **Next Engineering Step:** Wire real API credentials and validate end-to-end with sample inputs."
            )
        elif "copywriter" in system_prompt or "writer" in system_prompt:
            content = (
                f"### Launch Messaging Draft for: {goal_line}\n"
                "**Headline:** Ship smarter outcomes with coordinated AI specialists.\n\n"
                "**Summary:** Turn complex briefs into structured plans, assets, and reviews in minutes "
                "using a transparent, repeatable multi-agent workflow.\n\n"
                "**Call to Action:** Try the quickstart demo locally in under two minutes."
            )
        elif "review" in system_prompt or "qa" in system_prompt or "critic" in system_prompt:
            content = (
                f"### Quality Review for: {goal_line}\n"
                "- **Alignment:** Output directly addresses the stated goal and upstream context.\n"
                "- **Completeness:** Requirements, plan, execution details, and next steps are covered.\n"
                "- **Recommendations:** Add real-world benchmarks, edge-case validation, and user feedback loops.\n"
                "- **Verdict:** APPROVED for MVP launch with minor polish items noted."
            )
        else:
            content = (
                f"### Agent Output for: {goal_line}\n"
                "- Completed assigned task using upstream context.\n"
                "- Structured recommendations ready for the next stage in the workflow."
            )

        prompt_tokens = sum(len(m.content.split()) for m in messages)
        completion_tokens = len(content.split())
        return LLMResponse(
            content=content,
            model=self.model,
            provider="mock",
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )


class OpenAICompatibleProvider:
    """Zero-dependency client for any OpenAI `/chat/completions` compatible API.

    Works with OpenAI, Groq, OpenRouter, Together, Ollama, LM Studio, and vLLM.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    @classmethod
    def from_env(cls) -> "OpenAICompatibleProvider":
        """Create a provider instance configured from environment variables."""
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout=float(os.getenv("AGENT_TIMEOUT", "60")),
        )

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach LLM API at {endpoint}: {exc.reason}") from exc

        choices = body.get("choices") or []
        if not choices or "message" not in choices[0]:
            raise RuntimeError(f"Unexpected LLM API response format: {body}")

        content = str(choices[0]["message"].get("content", "")).strip()
        usage_raw: dict[str, Any] = body.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return LLMResponse(
            content=content,
            model=str(body.get("model", self.model)),
            provider="openai-compatible",
            usage=usage,
        )


def _extract_field(text: str, label: str) -> str:
    prefix = f"{label}:"
    for line in text.splitlines():
        if line.strip().lower().startswith(prefix):
            return line.split(":", 1)[1].strip()
    return ""
