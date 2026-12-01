"""Check the Gemini setup: one small call per tier, through the same free-tier
protection the agents use. Each call also appears as a trace in LangSmith.

Usage (from backend/):
    python scripts/llm_check.py
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langsmith import traceable  # noqa: E402

from app import config, llm  # noqa: E402
from app.errors import LLMUnavailableError  # noqa: E402

PROMPT = "In one short sentence, what does a bank's payment switch do?"


@traceable(name="llm_check")
async def main() -> int:
    print(f"main tier: {config.GEMINI_MODEL} ({config.GEMINI_MODEL_RPM:g} RPM)")
    print(f"fast tier: {config.GEMINI_FAST_MODEL} ({config.GEMINI_FAST_MODEL_RPM:g} RPM)\n")
    ok = True
    for tier in ("fast", "main"):
        start = time.perf_counter()
        try:
            reply = await llm.ainvoke(PROMPT, tier=tier, run_name=f"llm_check:{tier}")
        except LLMUnavailableError as exc:
            ok = False
            print(f"[{tier}] FAILED: {exc.public_message}\n        detail: {exc.internal_detail}")
            continue
        usage = getattr(reply, "usage_metadata", None) or {}
        print(f"[{tier}] {time.perf_counter() - start:.1f}s, tokens in/out "
              f"{usage.get('input_tokens')}/{usage.get('output_tokens')}")
        print(f"        {llm.text_of(reply).strip()}")
    print("\nModel state:", llm.status())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
