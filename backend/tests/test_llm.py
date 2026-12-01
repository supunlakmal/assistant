"""LLM layer tests with fake models and a fake clock: no API calls, no real waiting."""
import asyncio

import pytest

from app import config, llm
from app.errors import LLMUnavailableError


class FakeAPIError(Exception):
    """Mimics google.genai errors: an HTTP `code` and the JSON body in the message."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(f"{code} {message}")
        self.code = code


class FakeLLM:
    """ainvoke() pops the next behaviour: an exception to raise or a value to return."""

    def __init__(self, *behaviours):
        self.behaviours = list(behaviours)
        self.calls = 0

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        b = self.behaviours.pop(0) if self.behaviours else "ok"
        if isinstance(b, BaseException):
            raise b
        return b


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(round(seconds, 1))
        self.now += seconds


@pytest.fixture
def env(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(llm, "clock", clock)
    monkeypatch.setattr(llm, "sleep", clock.sleep)
    monkeypatch.setattr(llm, "_models", {})
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0)  # no jitter in tests
    monkeypatch.setattr(config, "GEMINI_MODEL", "main-model")
    monkeypatch.setattr(config, "GEMINI_FAST_MODEL", "fast-model")
    monkeypatch.setattr(config, "GEMINI_MODEL_RPM", 6)        # one call per 10 s
    monkeypatch.setattr(config, "GEMINI_FAST_MODEL_RPM", 60)  # one call per 1 s
    monkeypatch.setattr(config, "LLM_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "LLM_MAX_RETRY_WAIT_SECONDS", 30)
    monkeypatch.setattr(config, "LLM_MAX_QUEUE_SECONDS", 30)
    fakes: dict[str, FakeLLM] = {}
    monkeypatch.setattr(llm, "make_llm", lambda model: fakes.setdefault(model, FakeLLM()))
    return clock, fakes


def run(coro):
    return asyncio.run(coro)


# --- classification ----------------------------------------------------------

def test_classify():
    assert llm.classify(FakeAPIError(429, "'retryDelay': '12s'")).kind == "rate_limit"
    exhausted = llm.classify(FakeAPIError(429, "'retryDelay': '18470s'"))
    assert exhausted.kind == "quota_exhausted" and exhausted.retry_after == 18470
    assert llm.classify(FakeAPIError(404, "no longer available")).kind == "config"
    assert llm.classify(FakeAPIError(403)).kind == "auth"
    assert llm.classify(FakeAPIError(503)).kind == "transient"
    assert llm.classify(asyncio.TimeoutError()).kind == "timeout"


def test_status_code_found_in_cause_chain():
    try:
        try:
            raise FakeAPIError(429)
        except FakeAPIError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert llm._status_code(outer) == 429


def test_retry_delay_parsing():
    assert llm.retry_delay_seconds(Exception("... 'retryDelay': '7s' ...")) == 7
    assert llm.retry_delay_seconds(Exception("Please retry in 12.5s.")) == 12.5
    assert llm.retry_delay_seconds(Exception("nothing here")) is None


def test_models_for_tier(env):
    assert llm.models_for("fast") == ["fast-model", "main-model"]
    assert llm.models_for("main") == ["main-model", "fast-model"]
    with pytest.raises(ValueError):
        llm.models_for("huge")


# --- behaviour -----------------------------------------------------------------

def test_success_first_try(env):
    clock, fakes = env
    assert run(llm.ainvoke("hi", tier="main")) == "ok"
    assert fakes["main-model"].calls == 1 and clock.slept == []


def test_pacing_waits_instead_of_bursting(env):
    clock, fakes = env
    run(llm.ainvoke("a", tier="main"))
    run(llm.ainvoke("b", tier="main"))
    assert clock.slept == [10.0]  # 6 RPM -> second call waits 10 s for its slot
    assert fakes["main-model"].calls == 2


def test_short_rate_limit_is_retried_after_google_delay(env):
    clock, fakes = env
    fakes["main-model"] = FakeLLM(FakeAPIError(429, "'retryDelay': '5s'"), "answer")
    assert run(llm.ainvoke("hi", tier="main")) == "answer"
    assert 5.0 in clock.slept


def test_transient_errors_back_off_then_fall_back(env):
    clock, fakes = env
    fakes["main-model"] = FakeLLM(FakeAPIError(503), FakeAPIError(503), FakeAPIError(503))
    fakes["fast-model"] = FakeLLM("from fallback")
    assert run(llm.ainvoke("hi", tier="main")) == "from fallback"
    assert fakes["main-model"].calls == 3  # 1 try + 2 retries
    assert fakes["fast-model"].calls == 1


def test_exhausted_quota_cools_down_and_falls_back_without_retrying(env):
    clock, fakes = env
    fakes["main-model"] = FakeLLM(FakeAPIError(429, "'retryDelay': '3600s'"))
    fakes["fast-model"] = FakeLLM("lite answer", "lite again")
    assert run(llm.ainvoke("hi", tier="main")) == "lite answer"
    assert fakes["main-model"].calls == 1  # no retries against a used-up quota
    # The next call skips the cooling-down model entirely.
    assert run(llm.ainvoke("hi", tier="main")) == "lite again"
    assert fakes["main-model"].calls == 1
    assert llm.status()[0]["cooldown_seconds_left"] > 3000


def test_retired_model_falls_back_immediately(env):
    clock, fakes = env
    fakes["fast-model"] = FakeLLM(FakeAPIError(404, "no longer available"))
    fakes["main-model"] = FakeLLM("main answer")
    assert run(llm.ainvoke("hi", tier="fast")) == "main answer"
    assert fakes["fast-model"].calls == 1


def test_bad_key_fails_fast_with_503(env):
    clock, fakes = env
    fakes["main-model"] = FakeLLM(FakeAPIError(403, "API key not valid"))
    with pytest.raises(LLMUnavailableError) as info:
        run(llm.ainvoke("hi", tier="main"))
    assert info.value.status_code == 503
    assert fakes.get("fast-model") is None or fakes["fast-model"].calls == 0


def test_all_quotas_used_gives_friendly_quota_message(env):
    clock, fakes = env
    fakes["main-model"] = FakeLLM(FakeAPIError(429, "'retryDelay': '9999s'"))
    fakes["fast-model"] = FakeLLM(FakeAPIError(429, "'retryDelay': '9999s'"))
    with pytest.raises(LLMUnavailableError) as info:
        run(llm.ainvoke("hi", tier="main"))
    assert info.value.public_message == llm.QUOTA_MESSAGE
    assert "retryDelay" not in info.value.public_message  # no internals leak


def test_queue_too_long_moves_to_fallback(env, monkeypatch):
    clock, fakes = env
    monkeypatch.setattr(config, "LLM_MAX_QUEUE_SECONDS", 5)
    fakes["fast-model"] = FakeLLM("fast 1", "fast 2")
    run(llm.ainvoke("a", tier="main"))           # uses the main slot
    assert run(llm.ainvoke("b", tier="main")) == "fast 1"  # main needs 10 s > 5 s queue limit
    assert clock.slept == []


def test_build_adapts_the_model(env):
    clock, fakes = env

    class Wrapped:
        async def ainvoke(self, messages, config=None):
            return {"structured": True, "run_name": config["run_name"]}

    result = run(llm.ainvoke("hi", tier="fast", build=lambda m: Wrapped(), run_name="supervisor"))
    assert result == {"structured": True, "run_name": "supervisor"}


def test_text_of_handles_content_blocks():
    class Msg:
        text = "hello"
    assert llm.text_of(Msg()) == "hello"
