"""Public API for ai_agency."""

from .core import Agency, AgencyConfig, Agent, RunReport, Task, TaskResult
from .llm import LLMProvider, LLMResponse, Message, MockLLMProvider, OpenAICompatibleProvider
from .presets import (
    create_content_agency,
    create_default_agency,
    default_content_tasks,
    default_software_tasks,
)
from .tools import Tool, ToolRegistry, create_default_tools

__all__ = [
    "Agency",
    "AgencyConfig",
    "Agent",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
    "RunReport",
    "Task",
    "TaskResult",
    "Tool",
    "ToolRegistry",
    "create_content_agency",
    "create_default_agency",
    "create_default_tools",
    "default_content_tasks",
    "default_software_tasks",
]

__version__ = "0.1.0"
