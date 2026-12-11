"""Models that think before they answer get the output room their own replies show they need."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mockery.llm import REASONING_ALLOWANCE_CAP, InterviewCopilotLLM, LLMRuntimeConfig, _reasoning_tokens_spent

MODEL, SERVER = "local-thinker", "http://localhost:8100/v1"
KEY = (SERVER, MODEL)


def _response(content: str, finish: str, reasoning_tokens: int | None = None, thinking: str = "") -> Any:
    usage = None if reasoning_tokens is None else SimpleNamespace(
        prompt_tokens=100, completion_tokens=reasoning_tokens + len(content) // 4,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    msg = SimpleNamespace(content=content, reasoning_content=thinking or None, model_extra={})
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(finish_reason=finish, message=msg)])


class _ThinkingModel:
    def __init__(self, thinking_tokens: int, answer: str = '{"ok": true}', report_usage: bool = True) -> None:
        self.thinking_tokens, self.answer, self.report_usage = thinking_tokens, answer, report_usage
        self.requested, self.timeouts = [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw: Any) -> Any:
        budget = int(kw["max_tokens"])
        self.requested.append(budget)
        self.timeouts.append(float(kw["timeout"]))
        fits = budget >= self.thinking_tokens + len(self.answer) // 4 + 1
        spent = self.thinking_tokens if fits else min(budget, self.thinking_tokens)
        return _response(self.answer if fits else "", "stop" if fits else "length", spent if self.report_usage else None, "" if self.report_usage else "t" * spent * 3)


def _llm(tmp_path: Path, client: Any) -> InterviewCopilotLLM:
    cfg = LLMRuntimeConfig(tmp_path)
    cfg.provider, cfg.base_url = "omlx", SERVER
    llm = InterviewCopilotLLM(cfg)
    llm._client = lambda: client  # type: ignore[method-assign]
    return llm


def _fixed_llm(tmp_path: Path, content: str, finish: str, reasoning: int | None = None) -> tuple[InterviewCopilotLLM, list[int]]:
    calls: list[int] = []

    async def _create(**kw: Any) -> Any:
        calls.append(int(kw["max_tokens"]))
        return _response(content, finish, reasoning)

    return _llm(tmp_path, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))), calls


def _ask(llm: InterviewCopilotLLM, max_tokens: int) -> str:
    return asyncio.run(llm._complete_text(model=MODEL, system="Reply in JSON.", user="Go.", max_tokens=max_tokens, timeout=30.0))


def test_a_reply_lost_to_thinking_is_asked_for_again_with_room(tmp_path: Path) -> None:
    model = _ThinkingModel(thinking_tokens=850)
    llm = _llm(tmp_path, model)
    assert _ask(llm, 480) == '{"ok": true}' and model.requested[0] == 480 and len(model.requested) == 2
    assert model.requested[1] >= 850 + 480 // 2 and model.timeouts[1] > model.timeouts[0]
    model.requested.clear()
    assert _ask(llm, 160) == '{"ok": true}' and len(model.requested) == 1 and model.requested[0] > 850


def test_thinking_returned_as_text_is_counted_when_no_token_count_is_reported(tmp_path: Path) -> None:
    model = _ThinkingModel(thinking_tokens=600, report_usage=False)
    llm = _llm(tmp_path, model)
    assert _ask(llm, 300) == '{"ok": true}' and len(model.requested) >= 2 and llm._reasoning_allowance[KEY] > 0


@pytest.mark.parametrize(("text", "spent", "expected_allowance"), [
    ('{"cut": "off', 0, None),
    ('{"summary": "This answer ran past the', 100, 125),
])
def test_non_empty_truncated_replies_are_never_retried(tmp_path: Path, text: str, spent: int, expected_allowance: int | None) -> None:
    llm, calls = _fixed_llm(tmp_path, text, "length", spent)
    assert _ask(llm, 200) == text and calls == [200] and llm._reasoning_allowance.get(KEY) == expected_allowance


def test_extra_room_is_bounded_and_retries_stop(tmp_path: Path) -> None:
    model = _ThinkingModel(thinking_tokens=10**6)
    llm = _llm(tmp_path, model)
    assert _ask(llm, 480) == "" and len(model.requested) == 3
    assert max(model.requested) <= 480 + REASONING_ALLOWANCE_CAP and llm._reasoning_allowance[KEY] <= REASONING_ALLOWANCE_CAP


def test_unfinished_inline_thinking_counts_as_thinking() -> None:
    assert _reasoning_tokens_spent(None, "", "<think>Let me work through this " + "step " * 60) > 0
    assert _reasoning_tokens_spent(None, "", '<think>done</think>{"ok": true}') == 0 and _reasoning_tokens_spent(None, "", '{"ok": true}') == 0


def test_room_learned_on_one_server_is_not_given_to_another(tmp_path: Path) -> None:
    llm = _llm(tmp_path, _ThinkingModel(thinking_tokens=900))
    _ask(llm, 200)
    assert llm._reasoning_allowance[KEY] > 0
    llm.config.base_url, other = "http://localhost:1234/v1", _ThinkingModel(thinking_tokens=0)
    llm._client = lambda: other  # type: ignore[method-assign]
    _ask(llm, 200)
    assert other.requested == [200]


def test_a_reply_that_is_only_unfinished_thinking_becomes_a_labelled_built_in_hint(tmp_path: Path) -> None:
    llm, _ = _fixed_llm(tmp_path, "<think>The candidate has not yet said what they did, so " + "I should consider " * 40, "length")
    llm.config.fast_model = MODEL
    assert _ask(llm, 160) == ""
    reasons: list[str] = []
    hint = asyncio.run(llm.generate_practice_hint(
        interview_type="behavioral", target_level="Senior",
        current_question={"prompt": "Tell me about a missed deadline.", "carl_focus": "Ownership"},
        recent_turns=[{"role": "candidate", "text": "We were late."}], fallback_reasons=reasons,
    ))
    assert "<think>" not in hint and "consider" not in hint and len(reasons) == 1


def test_finished_inline_thinking_is_dropped_from_the_reply(tmp_path: Path) -> None:
    llm, _ = _fixed_llm(tmp_path, "<think>Short and warm.</think>Name the number you moved.", "stop")
    assert _ask(llm, 160) == "Name the number you moved."
