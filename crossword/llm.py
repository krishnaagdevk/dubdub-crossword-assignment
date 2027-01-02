"""One function that talks to any OpenAI-compatible endpoint and returns JSON."""
import hashlib
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, AuthenticationError, BadRequestError, OpenAI

load_dotenv()
CACHE = Path("data/llm_cache")
TRIES = 6


@lru_cache(maxsize=1)
def _client():
    missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Fill these in .env first: {', '.join(missing)}")
    # The SDK already retries 429/5xx/timeouts with exponential backoff.
    return OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                  max_retries=4, timeout=180)


def parse_json(text):
    """Pull the JSON object out of a reply that may have fences or <think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def _complete(messages, temperature):
    client, model = _client(), os.environ["LLM_MODEL"]
    effort = os.getenv("LLM_REASONING_EFFORT")  # some models think until they run out of tokens
    extra = {"reasoning_effort": effort, "stream": True} if effort else {}
    started = time.monotonic()
    try:
        reply = client.chat.completions.create(model=model, messages=messages, temperature=temperature, **extra)
    except BadRequestError as error:
        if "temperature" not in str(error).lower():
            raise
        reply = client.chat.completions.create(model=model, messages=messages, **extra)  # some models fix it
    if effort:  # read it live, so a model stuck in its own thinking can be cut off
        text = ""
        with reply:
            for chunk in reply:
                if time.monotonic() - started > 90:
                    raise ValueError("still thinking after 90 seconds")
                if chunk.choices:
                    text += chunk.choices[0].delta.content or ""
        return text
    if not reply.choices:
        raise ValueError("empty reply")
    return reply.choices[0].message.content or ""


def chat_json(system, user, temperature=0.0):
    """Replies are cached on disk, so an interrupted run resumes without paying twice."""
    # ponytail: no response_format, since not every compatible endpoint supports it.
    # Parsing plus retry works everywhere.
    _client()  # reports missing settings before anything else
    key = json.dumps([os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"], system, user, temperature]
                     + [e for e in [os.getenv("LLM_REASONING_EFFORT")] if e])
    cache = CACHE / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(TRIES):
        try:
            result = parse_json(_complete(messages, temperature))
            break
        except APIError as error:
            # The SDK does not retry a 404, but a proxy that blinks can return one.
            if attempt == TRIES - 1 or isinstance(error, (AuthenticationError, BadRequestError)):
                raise SystemExit(f"LLM request failed: {type(error).__name__}: {str(error)[:300]}")
            print(f"  {type(error).__name__}, trying again in {20 * (attempt + 1)}s", flush=True)
            time.sleep(20 * (attempt + 1))
        except ValueError:
            print(f"  model reply was empty or not JSON (try {attempt + 1} of {TRIES})", flush=True)
            if attempt == TRIES - 1:
                raise SystemExit(f"No valid JSON after {TRIES} tries. Use another LLM_MODEL.")
            messages[1] = {"role": "user", "content": user + "\n\nReply with the JSON object only."}
            temperature = 0.7  # at 0 a model that looped would loop again
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
