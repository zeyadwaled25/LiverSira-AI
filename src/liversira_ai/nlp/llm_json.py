"""One structured JSON call to an LLM: cached, retried once, and silent about content.

Used by the silver set (Phase 8 Amendment 5) and the Challenge-B generator. Neither may
print report text or item text, so every error message here names a reason only
(never the model output or the prompt).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from liversira_ai.nlp.llm_extraction import CallResult, LLMClient

Validator = Callable[[dict[str, Any]], "str | None"]


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class JsonCall:
    """The parsed object (None if the model never gave a valid one) and the raw calls."""

    obj: dict[str, Any] | None
    status: str  # "ok" | "invalid_output" | "refusal"
    error: str | None
    calls: list[CallResult]
    from_cache: bool


class JsonCache:
    """Valid answers on disk, keyed by (model, system, user, schema). Failed calls are not cached,
    so a re-run retries them."""

    def __init__(self, root: Path):
        self.root = root

    @staticmethod
    def key(model: str, system: str, user: str, schema: dict[str, Any]) -> str:
        return sha256_str("|".join([model, sha256_str(system), sha256_str(user), json.dumps(schema, sort_keys=True)]))

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.root / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def parse_json(raw: str | None, validate: Validator) -> tuple[dict[str, Any] | None, str | None]:
    """The object, or a reason it was rejected. The reason never quotes the output."""
    if raw is None or not raw.strip():
        return None, "empty response"
    try:
        obj = json.loads(_FENCE.sub("", raw))
    except json.JSONDecodeError as exc:
        return None, f"not valid JSON ({exc.msg} at position {exc.pos})"
    if not isinstance(obj, dict):
        return None, "the top level must be a JSON object"
    error = validate(obj)
    return (None, error) if error else (obj, None)


def call_json(client: LLMClient, system: str, user: str, schema: dict[str, Any], validate: Validator,
              cache: JsonCache | None = None) -> JsonCall:
    """Ask once; if the answer is invalid, show the model the reason and ask once more."""
    key = JsonCache.key(client.model, system, user, schema)
    cached = cache.get(key) if cache else None
    if cached is not None:
        obj, error = parse_json(cached["calls"][-1]["text"], validate)
        if obj is not None:
            return JsonCall(obj, "ok", None, [CallResult(**c) for c in cached["calls"]], True)

    messages = [{"role": "user", "content": user}]
    calls = [client.complete(system, messages, schema)]
    if calls[-1].stop_reason == "refusal":
        return JsonCall(None, "refusal", "refusal", calls, False)
    obj, error = parse_json(calls[-1].text, validate)
    if obj is None:
        retry = messages + [
            {"role": "assistant", "content": calls[-1].text or ""},
            {"role": "user", "content": f"That output was not valid: {error}. Return the JSON object again, "
                                        "following the required format exactly."},
        ]
        calls.append(client.complete(system, retry, schema))
        if calls[-1].stop_reason == "refusal":
            return JsonCall(None, "refusal", "refusal", calls, False)
        obj, error = parse_json(calls[-1].text, validate)
    if obj is None:
        return JsonCall(None, "invalid_output", error, calls, False)
    if cache:
        cache.put(key, {"model": client.model, "calls": [asdict(c) for c in calls]})
    return JsonCall(obj, "ok", None, calls, False)
