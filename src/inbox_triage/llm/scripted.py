"""A fake provider for tests: canned replies per task, every call recorded.

    provider = ScriptedProvider({
        "classify": {"intent": "request_refund", ...},       # same reply every time
        "draft": [first_reply, second_reply],                 # one per call, in order
        "critic": lambda call: {...},                         # computed from the call
    })

No network, no subprocess. Unknown tasks raise, so a test can't silently pass on
a call it didn't expect.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from inbox_triage.llm.base import LLMError, LLMProvider, LLMResponse, Usage


@dataclass
class ScriptedCall:
    task: str
    system: str
    prompt: str
    schema: dict | None
    model: str


Reply = dict | list | Callable[[ScriptedCall], Any]


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(
        self,
        replies: dict[str, Reply],
        *,
        model: str = "scripted-model",
        tokens: tuple[int, int] = (100, 20),
    ) -> None:
        super().__init__(model=model, max_concurrency=8)
        self.replies = dict(replies)
        self.tokens = tokens
        self.calls: list[ScriptedCall] = []
        self._cursor: dict[str, int] = {}

    def calls_for(self, task: str) -> list[ScriptedCall]:
        return [c for c in self.calls if c.task == task]

    async def _complete(
        self, *, task: str, system: str, prompt: str, schema: dict | None, model: str
    ) -> LLMResponse:
        call = ScriptedCall(task, system, prompt, schema, model)
        self.calls.append(call)
        if task not in self.replies:
            raise LLMError(f"ScriptedProvider has no reply for task {task!r}")
        reply = self.replies[task]
        if callable(reply):
            data = reply(call)
        elif isinstance(reply, list):
            i = self._cursor.get(task, 0)
            self._cursor[task] = i + 1
            data = reply[min(i, len(reply) - 1)]
        else:
            data = reply
        if isinstance(data, Exception):
            raise data
        return LLMResponse(
            text="" if schema is not None else str(data),
            data=data if schema is not None else None,
            usage=Usage(input_tokens=self.tokens[0], output_tokens=self.tokens[1]),
            latency_ms=1.0,
            model=model,
        )
