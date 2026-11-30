"""LLM clients for the roles in annotation_roles.json (Phase 8 Amendment 5), with shared pacing,
a small worker pool, a usage log and a load estimate.

    python -m scripts.nlp.llm.roles smoke      # one tiny call per distinct model; sends no project data
    python -m scripts.nlp.llm.roles estimate   # expected calls and tokens per model, and days under the limits
    python -m scripts.nlp.llm.roles usage      # tokens actually used, per model and UTC day

Keys come from the environment (or the Windows user environment), never from a file here.
"""

import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from liversira_ai.nlp import llm_extraction as le
from liversira_ai.nlp.llm_json import JsonCall, call_json
from scripts.nlp.llm.list_models import CONFIG, api_key

ROLES = Path(__file__).resolve().parent / "annotation_roles.json"
STATE_DIR = Path("data/processed/nlp/llm_state")
USAGE = Path("data/processed/nlp/llm_state/amendment5_usage.jsonl")


def load_roles() -> dict[str, Any]:
    return json.loads(ROLES.read_text(encoding="utf-8"))["roles"]


def load_settings() -> dict[str, Any]:
    return json.loads(ROLES.read_text(encoding="utf-8"))["settings"]


# ── pacing shared by every thread of this process ───────────────────────────
class SharedLimiter(le.RateLimiter):
    """The Phase 7 limiter (same state file format), safe across threads: one lock and one
    'last request' time per state file, so all clients of one model are paced together."""

    _locks: dict[str, threading.Lock] = {}
    _last: dict[str, float] = {}
    _guard = threading.Lock()

    def __init__(self, state_path: Path, rpm: int | None, rpd: int | None, tpd: int | None):
        super().__init__(state_path, rpm, rpd, tpd)
        with SharedLimiter._guard:
            self._lock = SharedLimiter._locks.setdefault(str(state_path), threading.Lock())
            SharedLimiter._last.setdefault(str(state_path), 0.0)

    def wait(self) -> None:
        with self._lock:
            state = self._state()
            if (self.rpd and state["requests"] >= self.rpd) or (self.tpd and state["tokens"] >= self.tpd):
                raise le.DailyLimitReached(f"daily cap reached for {self.state_path.stem}")
            if self.rpm:
                gap = 60.0 / self.rpm - (self.clock() - SharedLimiter._last[str(self.state_path)])
                if gap > 0:
                    self.sleep(gap)
            SharedLimiter._last[str(self.state_path)] = self.clock()

    def record(self, tokens: int) -> None:
        with self._lock:
            super().record(tokens)


def state_name(role: dict[str, Any], provider_spec: dict[str, Any]) -> str:
    """The provider's default model keeps the provider's state file (Phase 7 counts); another model of
    the same provider gets its own, because Groq's limits are per model."""
    if role["model"] == provider_spec["model"]:
        return role["provider"]
    return f"{role['provider']}__{role['model'].replace('/', '-')}"


def role_spec(role: dict[str, Any]) -> dict[str, Any]:
    providers = json.loads(CONFIG.read_text(encoding="utf-8"))["providers"]
    spec = dict(providers[role["provider"]])
    spec["state"] = state_name(role, spec)
    spec["model"] = role["model"]
    for key in ("extra", "max_tokens", "structured", "limits"):
        if key in role:
            spec[key] = role[key]
    return spec


def build(role: dict[str, Any]) -> le.LLMClient:
    spec = role_spec(role)
    key = api_key(spec["api_key_env"])
    if key:
        os.environ[spec["api_key_env"]] = key  # this process only
    limits = spec.get("limits", {})
    limiter = SharedLimiter(STATE_DIR / f"{spec['state']}.json", limits.get("rpm"), limits.get("rpd"), limits.get("tpd"))
    return le.OpenAICompatibleClient(spec["model"], spec["base_url"], spec["api_key_env"], structured=spec["structured"],
                                     max_tokens=spec["max_tokens"], extra=spec.get("extra"),
                                     max_retries=spec.get("max_retries", 4), limiter=limiter)


# ── usage log (tokens only, no content) ─────────────────────────────────────
_usage_lock = threading.Lock()


def log_usage(task: str, result: JsonCall) -> None:
    if result.from_cache:
        return
    rows = [{"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "task": task, "model": c.model_served,
             "input": c.input_tokens + c.cache_read_tokens, "output": c.output_tokens, "latency_ms": c.latency_ms}
            for c in result.calls]
    with _usage_lock:
        USAGE.parent.mkdir(parents=True, exist_ok=True)
        with USAGE.open("a", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in rows)


def call(task: str, client: le.LLMClient, system: str, user: str, schema: dict[str, Any], validate, cache) -> JsonCall:
    result = call_json(client, system, user, schema, validate, cache)
    log_usage(task, result)
    return result


# ── worker pool ─────────────────────────────────────────────────────────────
STOP_ERRORS = {"RateLimitError", "AuthenticationError", "PermissionDeniedError"}


def stop_reason(exc: Exception) -> str | None:
    """A reason to stop the whole run (daily cap, rate limit), or None to skip one unit of work."""
    if isinstance(exc, le.DailyLimitReached):
        return "daily cap reached"
    name = type(exc).__name__
    return name if name in STOP_ERRORS else None


@dataclass
class PoolOutcome:
    done: int
    skipped: int  # transport errors; retried on the next run
    stopped: str | None


def run_pool(units: Iterable[Any], work: Callable[[Any], Any], on_result: Callable[[Any, Any], None],
             workers: int) -> PoolOutcome:
    """Run ``work`` on each unit with ``workers`` threads. ``on_result`` runs in the calling thread, so
    checkpoints are written by one thread only. A cap or rate-limit error stops the remaining units."""
    stop = threading.Event()
    reason: list[str] = []

    def guarded(unit):
        if stop.is_set():
            return "not_run", None
        try:
            return "ok", work(unit)
        except Exception as exc:  # noqa: BLE001 - classified below
            why = stop_reason(exc)
            if why:
                stop.set()
                return "stop", why
            return "skip", type(exc).__name__

    done = skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(guarded, u): u for u in units}
        for future in as_completed(futures):
            status, value = future.result()
            if status == "ok":
                on_result(futures[future], value)
                done += 1
            elif status == "stop":
                reason.append(value)
            elif status == "skip":
                skipped += 1
    return PoolOutcome(done, skipped, reason[0] if reason else None)


def report_outcome(label: str, outcome: PoolOutcome) -> None:
    print(f"{label}: {outcome.done} units done, {outcome.skipped} skipped (transport errors, retried next run)"
          + (f"; stopped: {outcome.stopped}, run again later to resume" if outcome.stopped else ""))


# ── commands ────────────────────────────────────────────────────────────────
def all_models(roles: dict[str, Any]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for value in roles.values():
        for role in value if isinstance(value, list) else [value]:
            if role["model"] not in seen:
                seen.add(role["model"])
                out.append(role)
    return out


def smoke() -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
    ok = True
    for role in all_models(load_roles()):
        started = time.perf_counter()
        try:
            result = call_json(build(role), "Answer in JSON only.", 'What is 2 + 3? Reply as {"answer": <integer>}.',
                               schema, lambda o: None if o.get("answer") == 5 else "answer must be 5")
            status = result.status
        except Exception as exc:  # noqa: BLE001 - report every provider, then fail
            status = f"error {type(exc).__name__}"
        ok &= status == "ok"
        print(f"{role['provider']:7} {role['model']:40} {status:16} {time.perf_counter() - started:6.1f} s", flush=True)
    sys.exit(0 if ok else 1)


def estimate() -> None:
    """Expected load of both pipelines, from the real prompt and report sizes (no API call)."""
    from scripts.nlp import silver_set
    from scripts.nlp.transformers.extraction import generate_challenge_b

    rows = silver_set.estimate() + generate_challenge_b.estimate()
    per_model: dict[str, dict[str, float]] = {}
    print(f"{'task':34} {'model':26} {'calls':>6} {'input':>9} {'output':>8}")
    for task, role, calls, tokens_in, tokens_out in rows:
        print(f"{task:34} {role['model']:26} {calls:6.0f} {tokens_in:9.0f} {tokens_out:8.0f}")
        m = per_model.setdefault(role["model"], {"calls": 0, "tokens": 0, "role": role})
        m["calls"] += calls
        m["tokens"] += tokens_in + tokens_out * role.get("output_factor", 1)
    print("\nper model (tokens are approximate: characters / 4; output x the role's output_factor from the pilot)")
    for model, m in per_model.items():
        limits = role_spec(m["role"]).get("limits", {})
        days = max(m["calls"] / limits["rpd"] if limits.get("rpd") else 0,
                   m["tokens"] / limits["tpd"] if limits.get("tpd") else 0)
        print(f"  {model:26} calls {m['calls']:6.0f}  tokens {m['tokens']:9.0f}  "
              f"limits rpd={limits.get('rpd')} tpd={limits.get('tpd')}  -> about {math.ceil(days * 10) / 10} day(s)")


def usage() -> None:
    if not USAGE.exists():
        print("no usage logged yet")
        return
    totals: dict[tuple[str, str], list[int]] = {}
    for line in USAGE.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        t = totals.setdefault((r["at"][:10], r["model"]), [0, 0, 0])
        t[0] += 1
        t[1] += r["input"]
        t[2] += r["output"]
    for (day, model), (calls, tokens_in, tokens_out) in sorted(totals.items()):
        print(f"{day} {model:32} calls {calls:5}  input {tokens_in:9}  output {tokens_out:8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["smoke", "estimate", "usage"])
    args = parser.parse_args()
    {"smoke": smoke, "estimate": estimate, "usage": usage}[args.command]()


if __name__ == "__main__":
    main()
