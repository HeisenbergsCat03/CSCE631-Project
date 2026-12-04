"""TAMU AI gateway client (OpenAI-compatible), adapted from PA1-PA3.

- Every call carries a random nonce line: the gateway caches byte-identical
  requests and would otherwise return the same completion at temperature 1.
- Accept-Encoding: gzip (the local httpx build cannot decode brotli).
- Sonnet 4.5 has extended thinking forced on by the gateway; it is disabled.
"""

import os
import secrets
import time
from dataclasses import dataclass, asdict
from functools import cache
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_URL = "https://chat.tamu.ai/api"
HAIKU = "protected.Claude-Haiku-4.5"
SONNET = "protected.Claude Sonnet 4.5"
GPT = "protected.gpt-4.1-mini"   # pinned non-Anthropic model
TEMPERATURE = 1.0

# USD per token (input, output). Unknown models fall back to Sonnet prices so
# that cost tracking errs high.
PRICES = {HAIKU: (1.0e-6, 5.0e-6), SONNET: (3.0e-6, 15.0e-6), GPT: (0.4e-6, 1.6e-6)}


@dataclass
class Reply:
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    nonce: str
    seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


@cache
def _client() -> openai.OpenAI:
    return openai.OpenAI(
        base_url=BASE_URL, api_key=os.environ["TAMU_API_KEY"], timeout=120,
        default_headers={"Cookie": os.environ["TAMU_CF_COOKIE"], "Accept-Encoding": "gzip"})


def list_models() -> list[str]:
    return [m.id for m in _client().models.list().data]


def chat(messages: list[dict], model: str = HAIKU, max_tokens: int = 400,
         max_retries: int = 4) -> Reply:
    """One stateless completion. A nonce is appended to the first user turn."""
    nonce = secrets.token_hex(4)
    msgs = [dict(m) for m in messages]
    first_user = next(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs[first_user]["content"] += f"\n\n(Session ID: {nonce})"
    extra = {"thinking": {"type": "disabled"}} if "Sonnet" in model else None
    last: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            stream = _client().chat.completions.create(
                model=model, messages=msgs, temperature=TEMPERATURE, max_tokens=max_tokens,
                extra_body=extra, stream=True, stream_options={"include_usage": True})
            text, usage = "", None
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    text += chunk.choices[0].delta.content
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
            if not text:
                raise RuntimeError("empty response (expired TAMU_CF_COOKIE?)")
            pt = usage.prompt_tokens if usage else 0
            ct = usage.completion_tokens if usage else 0
            pin, pout = PRICES.get(model, PRICES[SONNET])
            return Reply(model, text, pt, ct, pt * pin + ct * pout, nonce, time.time() - t0)
        except Exception as exc:  # noqa: BLE001 - retried, then re-raised
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"API call failed after {max_retries} attempts: {last!r}") from last
