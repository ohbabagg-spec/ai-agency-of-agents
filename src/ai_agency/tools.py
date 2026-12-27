"""Safe tool definitions and built-in utilities for agents."""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Tool:
    """A callable capability exposed to agents."""

    name: str
    description: str
    func: Callable[[str], str]

    def run(self, argument: str) -> str:
        return self.func(argument)


class ToolRegistry:
    """Registry managing named tools that agents can invoke."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def describe(self) -> str:
        if not self._tools:
            return "None"
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())

    def execute(self, name: str, argument: str) -> str:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: '{name}'")
        return tool.run(argument)


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions using AST parsing."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent magnitude exceeds safe limit (100).")
            return _BINARY_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    result = _eval(tree)
    return str(int(result)) if result.is_integer() else f"{result:.6g}"


def word_count(text: str) -> str:
    """Count words, lines, and characters in the provided text."""
    words = len(text.split())
    lines = len(text.splitlines()) if text else 0
    chars = len(text)
    return f"words={words}, lines={lines}, chars={chars}"


def extract_bullets(text: str) -> str:
    """Extract bulleted or numbered lines from text."""
    items = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("- ", "* ")) or (len(line) > 2 and line[0].isdigit() and line[1:3] in (". ", ") ")):
            items.append(line)
    return "\n".join(items) if items else "No bullet items found."


def json_validator(text: str) -> str:
    """Validate whether a string is well-formed JSON."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return f"INVALID JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
    kind = type(parsed).__name__
    return f"VALID JSON ({kind})"


def create_default_tools() -> ToolRegistry:
    """Create a ToolRegistry preloaded with safe built-in utility tools."""
    return ToolRegistry(
        [
            Tool(
                name="calculator",
                description="Safely evaluate basic arithmetic expressions (e.g., '12 * (4 + 3)').",
                func=safe_calculate,
            ),
            Tool(
                name="word_count",
                description="Count words, lines, and characters in a text snippet.",
                func=word_count,
            ),
            Tool(
                name="extract_bullets",
                description="Extract bulleted or numbered items from Markdown text.",
                func=extract_bullets,
            ),
            Tool(
                name="json_validator",
                description="Check whether input text is valid JSON.",
                func=json_validator,
            ),
        ]
    )
