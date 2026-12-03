"""Gemini LLM access, built to live within free-tier limits.

Two tiers (see config / .env):
- "fast"  GEMINI_FAST_MODEL (e.g. gemini-3.5-flash-lite): routing, supervision,
          RLM sub-agents. Many small calls; speed and quota matter most.
- "main"  GEMINI_MODEL (e.g. gemini-3.5-flash): research synthesis and the final
          answer. Fewer calls; quality matters most.

Free-tier protection, in the order it applies to one call:
1. Client-side pacing: a per-model token bucket (GEMINI_*_RPM requests/minute).
   A call WAITS for a slot (up to LLM_MAX_QUEUE_SECONDS) instead of firing and
   getting a 429 from Google.
2. Retries: 429 with a short retry delay, 5xx and timeouts are retried with
   exponential backoff + jitter (LLM_MAX_RETRIES), honouring Google's retryDelay.
3. Cooldown: a 429 with a long retry delay means a daily quota is used up; the
   model is skipped until the delay passes, without wasting more requests.
4. Fallback: if a model can't answer (quota, outage, retired model), the other
   tier's model is tried, so "main" degrades to the lighter model instead of failing.
5. If nothing can answer: LLMUnavailableError (503) with a safe message that says
   whether it is a temporary quota limit.

Every call is traced in LangSmith automatically (LangChain integration) and
logged as `llm_call` with model, tier, attempts, duration and token usage.

Design patterns:
- Adapter / facade: the rest of the code calls this module, not Gemini, so
  changing the LLM provider means changing one file.
- Token bucket: client-side pacing per model.
- Retry with exponential backoff and jitter.
- Cooldown (similar to a circuit breaker): a model out of quota is skipped.
- Fallback: the other model tier is tried when one cannot answer.
"""
import asyncio
import logging
import random
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from app import config
from app.errors import LLMUnavailableError
from app.rate_limit import TokenBucket

log = logging.getLogger(__name__)

TIERS = ("fast", "main")
QUOTA_MESSAGE = (
    "The assistant has reached its AI usage limit for now. Please try again in a little while."
)


# --- error classification ---------------------------------------------------

def _status_code(exc: BaseException) -> int | None:
    """HTTP status from a Gemini error (on the exception or anywhere in its cause chain)."""
    seen = 0
    while exc is not None and seen < 5:
        for attr in ("code", "status_code"):
            value = getattr(exc, attr, None)
            if isinstance(value, int) and 100 <= value < 600:
                return value
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


_RETRY_DELAY = re.compile(r"retry(?:Delay'?\"?:\s*'?\"?| in )(\d+(?:\.\d+)?)s", re.IGNORECASE)


def retry_delay_seconds(exc: BaseException) -> float | None:
    """Google's suggested wait from a 429 ('retryDelay': '12s' / 'Please retry in 12.3s')."""
    match = _RETRY_DELAY.search(str(exc))
    return float(match.group(1)) if match else None


@dataclass
class Failure:
    kind: str  # "rate_limit", "quota_exhausted", "transient", "auth", "config", "timeout"
    retry_after: float | None = None


def classify(exc: BaseException) -> Failure:
    if isinstance(exc, asyncio.TimeoutError):
        return Failure("timeout")
    code = _status_code(exc)
    if code == 429:
        delay = retry_delay_seconds(exc)
        if delay is not None and delay > config.LLM_MAX_RETRY_WAIT_SECONDS:
            return Failure("quota_exhausted", delay)
        return Failure("rate_limit", delay)
    if code in (401, 403):
        return Failure("auth")
    if code in (400, 404):
        return Failure("config")  # bad request or retired / unknown model
    return Failure("transient")  # 5xx, network errors, anything unexpected


# --- per-model state ----------------------------------------------------------

@dataclass
class ModelState:
    name: str
    bucket: TokenBucket
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cooldown_until: float = 0.0  # monotonic time; set when a daily quota is exhausted
    calls: int = 0
    failures: int = 0


_models: dict[str, ModelState] = {}
_llms: dict[str, Any] = {}
clock: Callable[[], float] = time.monotonic  # replaced in tests
sleep = asyncio.sleep  # replaced in tests


def _rpm(model: str) -> float:
    if model == config.GEMINI_MODEL:
        return config.GEMINI_MODEL_RPM
    return config.GEMINI_FAST_MODEL_RPM


def _state(model: str) -> ModelState:
    if model not in _models:
        rpm = _rpm(model)
        # Capacity 1: requests are spread evenly instead of bursting into a 429.
        _models[model] = ModelState(
            model, TokenBucket(capacity=1, refill_rate=rpm / 60, tokens=1, updated_at=clock())
        )
    return _models[model]


def make_llm(model: str):
    """The LangChain chat model for `model` (created once). Its own retries are off:
    this module decides when to retry, wait or fall back."""
    if model not in _llms:
        if not config.GOOGLE_API_KEY:
            raise LLMUnavailableError("GOOGLE_API_KEY is not set in backend/.env")
        from langchain_google_genai import ChatGoogleGenerativeAI

        _llms[model] = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=config.GOOGLE_API_KEY,
            max_retries=0,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
    return _llms[model]


def models_for(tier: str) -> list[str]:
    """Primary model for the tier, then the other tier's model as fallback."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    primary, other = (
        (config.GEMINI_FAST_MODEL, config.GEMINI_MODEL) if tier == "fast"
        else (config.GEMINI_MODEL, config.GEMINI_FAST_MODEL)
    )
    return [primary] if other == primary else [primary, other]


async def _wait_for_slot(state: ModelState) -> bool:
    """Wait for the model's pacing bucket. False if the wait would be too long."""
    async with state.lock:  # FIFO-ish: one waiter at a time per model
        while True:
            allowed, retry_after = state.bucket.try_consume(clock())
            if allowed:
                return True
            if retry_after > config.LLM_MAX_QUEUE_SECONDS:
                return False
            await sleep(retry_after)


def _backoff(attempt: int, hint: float | None) -> float:
    base = hint if hint is not None else min(2 ** attempt, 16)
    return base + random.uniform(0, 1)  # jitter, so parallel callers don't retry in lockstep


# --- public API ---------------------------------------------------------------

async def ainvoke(
    messages: Any,
    *,
    tier: str = "main",
    build: Callable[[Any], Any] | None = None,
    run_name: str | None = None,
    parent_config: dict | None = None,
) -> Any:
    """Call the LLM for `tier` with all the free-tier protection above.

    `build` adapts the chat model before the call, e.g.
    `build=lambda llm: llm.with_structured_output(Plan)`. `run_name` names the
    LangSmith run (e.g. "supervisor"). `parent_config` is the calling LangGraph
    node's config, so the LLM run nests under that node in the trace.
    Returns whatever the runnable returns.
    """
    quota_hit = False
    for model in models_for(tier):
        state = _state(model)
        now = clock()
        if state.cooldown_until > now:
            quota_hit = True
            log.info("llm_skip_cooldown", extra={"model": model, "seconds_left": round(state.cooldown_until - now)})
            continue

        runnable = make_llm(model)
        if build:
            runnable = build(runnable)
        cfg = _call_config(parent_config, run_name or f"llm:{tier}", tier, model)

        for attempt in range(config.LLM_MAX_RETRIES + 1):
            if not await _wait_for_slot(state):
                log.warning("llm_queue_full", extra={"model": model, "tier": tier})
                break  # too busy: try the fallback model
            start = time.perf_counter()
            try:
                result = await asyncio.wait_for(
                    runnable.ainvoke(messages, config=cfg), config.LLM_TIMEOUT_SECONDS
                )
            except Exception as exc:  # classified below; never leaks to the user
                failure = classify(exc)
                state.failures += 1
                log.warning(
                    "llm_error",
                    extra={"model": model, "tier": tier, "attempt": attempt + 1, "kind": failure.kind,
                           "retry_after": failure.retry_after, "error": repr(exc)[:300]},
                )
                if failure.kind == "auth":
                    raise LLMUnavailableError(f"Gemini rejected the API key: {exc!r}") from exc
                if failure.kind == "config":
                    break  # retired model / bad request: retrying won't help
                if failure.kind == "quota_exhausted":
                    quota_hit = True
                    state.cooldown_until = clock() + (failure.retry_after or 60)
                    break
                if failure.kind == "rate_limit":
                    quota_hit = True
                if attempt < config.LLM_MAX_RETRIES:
                    await sleep(_backoff(attempt, failure.retry_after))
                continue
            state.calls += 1
            usage = getattr(result, "usage_metadata", None) or {}
            log.info(
                "llm_call",
                extra={"model": model, "tier": tier, "attempts": attempt + 1,
                       "fallback": model != models_for(tier)[0],
                       "duration_ms": round((time.perf_counter() - start) * 1000),
                       "input_tokens": usage.get("input_tokens"),
                       "output_tokens": usage.get("output_tokens")},
            )
            return result
        log.warning("llm_fallback", extra={"from_model": model, "tier": tier})

    raise LLMUnavailableError(
        f"no model could answer for tier {tier}",
        public_message=QUOTA_MESSAGE if quota_hit else None,
    )


def _call_config(parent: dict | None, run_name: str, tier: str, model: str) -> dict:
    cfg = dict(parent or {})
    cfg["run_name"] = run_name
    cfg["metadata"] = {**(cfg.get("metadata") or {}), "tier": tier, "model": model}
    return cfg


async def astream_text(
    messages: Any,
    *,
    tier: str = "main",
    run_name: str | None = None,
    parent_config: dict | None = None,
) -> AsyncIterator[str]:
    """Stream the answer text, with the same pacing / retry / cooldown / fallback
    as `ainvoke` up to the first token. Once text has been sent to the user a
    failure can't be retried invisibly, so it raises LLMUnavailableError."""
    quota_hit = False
    for model in models_for(tier):
        state = _state(model)
        if state.cooldown_until > clock():
            quota_hit = True
            continue
        runnable = make_llm(model)
        cfg = _call_config(parent_config, run_name or f"llm:{tier}", tier, model)

        for attempt in range(config.LLM_MAX_RETRIES + 1):
            if not await _wait_for_slot(state):
                break
            started = False
            start = time.perf_counter()
            try:
                stream = runnable.astream(messages, config=cfg).__aiter__()
                # Wait for the first chunk under the timeout; later chunks flow freely.
                first = await asyncio.wait_for(stream.__anext__(), config.LLM_TIMEOUT_SECONDS)
                started = True
                if text := text_of(first):
                    yield text
                async for chunk in stream:
                    if text := text_of(chunk):
                        yield text
            except StopAsyncIteration:
                pass  # empty answer
            except Exception as exc:
                if started:
                    log.error("llm_stream_broken", extra={"model": model, "error": repr(exc)[:300]})
                    raise LLMUnavailableError(f"stream from {model} broke: {exc!r}") from exc
                failure = classify(exc)
                state.failures += 1
                log.warning("llm_error", extra={"model": model, "tier": tier, "attempt": attempt + 1,
                                                "kind": failure.kind, "stream": True,
                                                "error": repr(exc)[:300]})
                if failure.kind == "auth":
                    raise LLMUnavailableError(f"Gemini rejected the API key: {exc!r}") from exc
                if failure.kind == "config":
                    break
                if failure.kind == "quota_exhausted":
                    quota_hit = True
                    state.cooldown_until = clock() + (failure.retry_after or 60)
                    break
                if failure.kind == "rate_limit":
                    quota_hit = True
                if attempt < config.LLM_MAX_RETRIES:
                    await sleep(_backoff(attempt, failure.retry_after))
                continue
            state.calls += 1
            log.info("llm_call", extra={"model": model, "tier": tier, "attempts": attempt + 1,
                                        "stream": True, "fallback": model != models_for(tier)[0],
                                        "duration_ms": round((time.perf_counter() - start) * 1000)})
            return
        log.warning("llm_fallback", extra={"from_model": model, "tier": tier, "stream": True})

    raise LLMUnavailableError(
        f"no model could stream for tier {tier}",
        public_message=QUOTA_MESSAGE if quota_hit else None,
    )


def text_of(message: Any) -> str:
    """Plain text of a chat result (Gemini 3 returns a list of content blocks)."""
    text = getattr(message, "text", None)
    if isinstance(text, str):  # langchain-core 1.x: property (a str subclass)
        return str(text)
    if callable(text):  # older langchain-core: .text() method
        return str(text())
    return str(getattr(message, "content", message))


def status() -> list[dict[str, Any]]:
    """Per-model pacing and cooldown state, for the admin screen and debugging."""
    now = clock()
    return [
        {"model": s.name, "rpm": _rpm(s.name), "calls": s.calls, "failures": s.failures,
         "cooldown_seconds_left": max(0, round(s.cooldown_until - now))}
        for s in _models.values()
    ]
