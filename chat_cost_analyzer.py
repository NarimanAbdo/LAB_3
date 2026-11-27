#!/usr/bin/env python3
"""
chat_cost_analyzer.py
=====================

Call the OpenAI **Chat Completions API** and get an automatic token & cost
analysis for every request.

Pipeline for each request
-------------------------
1. Pre-flight   - count the prompt tokens locally (tiktoken) and estimate the
                  worst-case cost *before* anything is sent.
2. API call     - client.chat.completions.create(...)
3. Usage        - read the exact `usage` block returned by the API:
                  prompt / cached / completion / reasoning tokens.
4. Cost         - price each bucket separately (uncached input, cached input,
                  output) using a per-1M-token price table.
5. Analysis     - estimate-vs-actual accuracy, output speed, cost per 1K calls,
                  monthly projection, and the same usage priced on other models.
6. Log          - append the call to a CSV file; `--summary` aggregates it.

Quick start
-----------
    python -m pip install -r requirements.txt
    export OPENAI_API_KEY="sk-..."          # PowerShell: $env:OPENAI_API_KEY="sk-..."

    python chat_cost_analyzer.py "Explain what a token is in two sentences."
    python chat_cost_analyzer.py --model gpt-4o-mini --system "Be brief." "Hi"
    python chat_cost_analyzer.py --prompts-file sample_prompts.txt
    python chat_cost_analyzer.py --summary
    python chat_cost_analyzer.py --mock "Hello"      # offline demo, no key

Run `python chat_cost_analyzer.py --help` for every option.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #
# USD per 1,000,000 tokens (Standard tier, text tokens).
# Prices change: check https://openai.com/api/pricing and override with
# --pricing my_prices.json or --input-price / --cached-price / --output-price.
PRICING_SOURCE = "OpenAI list prices (Standard tier). Verify at https://openai.com/api/pricing"

DEFAULT_PRICING: dict[str, dict[str, float]] = {
    # gpt-6-luna: prompts above 272K input tokens are billed at a higher long-context rate.
    "gpt-6-luna":   {"input": 0.10, "cached_input": 0.01,  "output": 0.50},
    "gpt-5":        {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gpt-5-mini":   {"input": 0.25, "cached_input": 0.025, "output": 2.00},
    "gpt-5-nano":   {"input": 0.05, "cached_input": 0.005, "output": 0.40},
    "gpt-4.1":      {"input": 2.00, "cached_input": 0.50,  "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10,  "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    "gpt-4o":       {"input": 2.50, "cached_input": 1.25,  "output": 10.00},
    "gpt-4o-mini":  {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "o3":           {"input": 2.00, "cached_input": 0.50,  "output": 8.00},
    "o4-mini":      {"input": 1.10, "cached_input": 0.275, "output": 4.40},
}

DEFAULT_MODEL = "gpt-6-luna"  # overridden by -m or OPENAI_MODEL (env or .env)
DEFAULT_MAX_COMPLETION_TOKENS = 2048
DEFAULT_LOG_FILE = "usage_log.csv"
PER_MILLION = 1_000_000

_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")  # e.g. gpt-4o-mini-2024-07-18


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""
    input: float
    cached_input: float
    output: float


def load_pricing(path: str | Path | None = None) -> dict[str, ModelPrice]:
    """Built-in price table, optionally merged with a JSON file of overrides.

    JSON format: {"model-name": {"input": 0.25, "cached_input": 0.025, "output": 2.0}}
    `cached_input` is optional and defaults to `input` (i.e. no caching discount).
    """
    raw: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_PRICING.items()}
    if path:
        with open(path, encoding="utf-8") as fh:
            overrides = json.load(fh)
        for model, prices in overrides.items():
            raw[model] = {**raw.get(model, {}), **prices}
    table = {}
    for model, p in raw.items():
        if "input" not in p or "output" not in p:
            raise ValueError(f"Pricing for '{model}' needs at least 'input' and 'output'.")
        table[model] = ModelPrice(
            input=float(p["input"]),
            cached_input=float(p.get("cached_input", p["input"])),
            output=float(p["output"]),
        )
    return table


def resolve_price(model: str, table: dict[str, ModelPrice]) -> tuple[str, ModelPrice] | None:
    """Find the price for a model name, accepting dated snapshots.

    "gpt-4o-mini-2024-07-18" -> "gpt-4o-mini". Deliberately *no* loose prefix
    matching, so "gpt-5-pro" is never silently billed at "gpt-5" prices.
    """
    for name in (model, _SNAPSHOT_SUFFIX.sub("", model)):
        if name in table:
            return name, table[name]
    return None


# --------------------------------------------------------------------------- #
# Token counting (pre-flight estimate)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def get_encoder(model: str):
    """Return a tiktoken encoder for the model, or None if unavailable.

    tiktoken downloads its vocab file on first use; offline machines fall back
    to a byte-length heuristic (marked "heuristic" in the report).
    """
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        pass  # model unknown to this tiktoken version -> use the modern default
    except Exception:
        return None
    try:
        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


def count_text_tokens(text: str, encoder=None) -> int:
    if not text:
        return 0
    if encoder is None:
        # ~4 bytes per token for English; UTF-8 Arabic letters are 2 bytes,
        # so this gives ~2 chars/token for Arabic, which is roughly right.
        return max(1, math.ceil(len(text.encode("utf-8")) / 4))
    return len(encoder.encode(text, disallowed_special=()))


def count_message_tokens(messages: list[dict[str, str]], encoder=None) -> int:
    """Approximate prompt tokens for a chat request (OpenAI cookbook formula).

    Each message costs ~3 framing tokens plus its content; every reply is
    primed with 3 more tokens. The API's own count is the source of truth.
    """
    total = 3
    for message in messages:
        total += 3
        for key, value in message.items():
            total += count_text_tokens(str(value), encoder)
            if key == "name":
                total += 1
    return total


# --------------------------------------------------------------------------- #
# Usage & cost
# --------------------------------------------------------------------------- #
@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0        # part of prompt_tokens served from the prompt cache
    reasoning_tokens: int = 0     # part of completion_tokens the model "thought" (hidden, billed)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def uncached_prompt_tokens(self) -> int:
        return self.prompt_tokens - self.cached_tokens

    @property
    def visible_completion_tokens(self) -> int:
        return self.completion_tokens - self.reasoning_tokens


@dataclass
class Cost:
    input: float
    cached_input: float
    output: float

    @property
    def total(self) -> float:
        return self.input + self.cached_input + self.output


def usage_from_response(response: Any) -> Usage:
    """Extract token counts from a Chat Completions response object."""
    u = getattr(response, "usage", None)
    if u is None:
        raise RuntimeError("The API response contains no `usage` block.")
    prompt_details = getattr(u, "prompt_tokens_details", None)
    completion_details = getattr(u, "completion_tokens_details", None)
    return Usage(
        prompt_tokens=u.prompt_tokens or 0,
        completion_tokens=u.completion_tokens or 0,
        cached_tokens=(getattr(prompt_details, "cached_tokens", 0) or 0) if prompt_details else 0,
        reasoning_tokens=(getattr(completion_details, "reasoning_tokens", 0) or 0) if completion_details else 0,
    )


def calculate_cost(usage: Usage, price: ModelPrice) -> Cost:
    return Cost(
        input=usage.uncached_prompt_tokens * price.input / PER_MILLION,
        cached_input=usage.cached_tokens * price.cached_input / PER_MILLION,
        output=usage.completion_tokens * price.output / PER_MILLION,
    )


def estimate_max_cost(prompt_tokens: int, max_completion_tokens: int, price: ModelPrice) -> float:
    """Upper bound: no cache hits and the model uses every allowed output token."""
    return calculate_cost(Usage(prompt_tokens, max_completion_tokens), price).total


# --------------------------------------------------------------------------- #
# API call
# --------------------------------------------------------------------------- #
def build_messages(prompt: str, system: str | None = None) -> list[dict[str, str]]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def call_chat_completion(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    max_completion_tokens: int | None = DEFAULT_MAX_COMPLETION_TOKENS,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> tuple[Any, float]:
    """Send one Chat Completions request. Returns (response, latency_seconds).

    Uses `max_completion_tokens` (works on every current model; reasoning
    models reject the legacy `max_tokens`). Optional parameters are only sent
    when set, because some models reject e.g. a non-default temperature.
    """
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if max_completion_tokens:
        kwargs["max_completion_tokens"] = max_completion_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    start = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    return response, time.perf_counter() - start


def mock_chat_completion(model: str, messages: list[dict[str, str]], encoder=None) -> tuple[Any, float]:
    """Offline stand-in for the API (--mock). Token counts are local estimates."""
    reply = (
        "[MOCK RESPONSE - no API call was made] This simulated answer lets you "
        "try the token and cost report without an API key."
    )
    usage = SimpleNamespace(
        prompt_tokens=count_message_tokens(messages, encoder),
        completion_tokens=count_text_tokens(reply, encoder),
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    choice = SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")
    return SimpleNamespace(model=model, choices=[choice], usage=usage), 0.35


# --------------------------------------------------------------------------- #
# Result of one call
# --------------------------------------------------------------------------- #
@dataclass
class CallResult:
    timestamp: str
    model: str                      # model requested
    served_model: str               # model the API says it used (often a dated snapshot)
    prompt: str
    reply: str
    finish_reason: str
    usage: Usage
    estimated_prompt_tokens: int
    estimate_method: str            # "tiktoken" or "heuristic"
    latency_s: float
    max_completion_tokens: int | None
    price_key: str | None = None
    price: ModelPrice | None = None
    cost: Cost | None = None
    max_cost_estimate: float | None = None
    mock: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def estimate_error_pct(self) -> float | None:
        if not self.usage.prompt_tokens:
            return None
        return (self.estimated_prompt_tokens - self.usage.prompt_tokens) / self.usage.prompt_tokens * 100

    @property
    def output_tokens_per_s(self) -> float | None:
        if self.latency_s <= 0:
            return None
        return self.usage.completion_tokens / self.latency_s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage"]["total_tokens"] = self.usage.total_tokens
        d["usage"]["uncached_prompt_tokens"] = self.usage.uncached_prompt_tokens
        d["usage"]["visible_completion_tokens"] = self.usage.visible_completion_tokens
        if self.cost:
            d["cost"]["total"] = self.cost.total
        d["estimate_error_pct"] = self.estimate_error_pct
        d["output_tokens_per_s"] = self.output_tokens_per_s
        return d


def run_request(
    prompt: str,
    *,
    model: str,
    system: str | None,
    pricing: dict[str, ModelPrice],
    client: Any = None,
    max_completion_tokens: int | None = DEFAULT_MAX_COMPLETION_TOKENS,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    mock: bool = False,
) -> CallResult:
    messages = build_messages(prompt, system)

    # 1) Pre-flight estimate
    encoder = get_encoder(model)
    estimated = count_message_tokens(messages, encoder)
    resolved = resolve_price(model, pricing)
    max_cost = None
    if resolved and max_completion_tokens:
        max_cost = estimate_max_cost(estimated, max_completion_tokens, resolved[1])

    # 2) Call
    if mock:
        response, latency = mock_chat_completion(model, messages, encoder)
    else:
        response, latency = call_chat_completion(
            client, model, messages, max_completion_tokens, temperature, reasoning_effort
        )

    # 3) Usage  4) Cost
    usage = usage_from_response(response)
    served_model = getattr(response, "model", None) or model
    choice = response.choices[0]
    reply = choice.message.content or ""
    finish_reason = choice.finish_reason or "unknown"

    resolved = resolve_price(served_model, pricing) or resolved
    cost = calculate_cost(usage, resolved[1]) if resolved else None

    warnings = []
    if not resolved:
        warnings.append(
            f"No price found for '{served_model}'. Add it with --pricing FILE.json "
            "or --input-price/--output-price to get a cost."
        )
    if finish_reason == "length":
        hint = (" Most of the budget went to hidden reasoning tokens; try --reasoning-effort low."
                if usage.reasoning_tokens > usage.visible_completion_tokens else "")
        warnings.append(f"Reply was cut off by --max-tokens ({max_completion_tokens}).{hint}")

    return CallResult(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model=model,
        served_model=served_model,
        prompt=prompt,
        reply=reply,
        finish_reason=finish_reason,
        usage=usage,
        estimated_prompt_tokens=estimated,
        estimate_method="tiktoken" if encoder is not None else "heuristic",
        latency_s=latency,
        max_completion_tokens=max_completion_tokens,
        price_key=resolved[0] if resolved else None,
        price=resolved[1] if resolved else None,
        cost=cost,
        max_cost_estimate=max_cost,
        mock=mock,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
WIDTH = 64


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def _pct(part: float, whole: float) -> str:
    return f"{part / whole * 100:5.1f}%" if whole else "    -"


def _rule(title: str = "", char: str = "=") -> str:
    if not title:
        return char * WIDTH
    title = f" {title} "
    left = (WIDTH - len(title)) // 2
    return char * left + title + char * (WIDTH - left - len(title))


def compare_models(usage: Usage, pricing: dict[str, ModelPrice]) -> list[tuple[str, float]]:
    """Price the same token usage on every model in the table, cheapest first."""
    return sorted(((m, calculate_cost(usage, p).total) for m, p in pricing.items()), key=lambda x: x[1])


def format_report(
    r: CallResult,
    pricing: dict[str, ModelPrice],
    daily_requests: int = 1000,
    show_reply: bool = True,
    show_comparison: bool = True,
) -> str:
    u = r.usage
    out: list[str] = []
    add = out.append

    if show_reply:
        add(_rule("REPLY"))
        add(r.reply.strip() or "(empty reply)")
        add("")

    add(_rule("TOKEN & COST ANALYSIS"))
    if r.mock:
        add("!! MOCK MODE: no API call was made; numbers are local estimates.")
    served = r.served_model + (f"  (priced as {r.price_key})" if r.price_key and r.price_key != r.served_model else "")
    add(f"Model            {served}")
    add(f"Latency          {r.latency_s:.2f} s      finish_reason: {r.finish_reason}")
    add("")

    add(_rule("TOKENS", "-"))
    add(f"Prompt (input)          {u.prompt_tokens:>10,}")
    add(f"  - uncached            {u.uncached_prompt_tokens:>10,}")
    add(f"  - cached              {u.cached_tokens:>10,}   {_pct(u.cached_tokens, u.prompt_tokens)} of prompt")
    add(f"Completion (output)     {u.completion_tokens:>10,}")
    add(f"  - visible answer      {u.visible_completion_tokens:>10,}")
    add(f"  - reasoning (hidden)  {u.reasoning_tokens:>10,}   {_pct(u.reasoning_tokens, u.completion_tokens)} of output")
    add(f"Total                   {u.total_tokens:>10,}")
    add(f"Input / output ratio    {u.prompt_tokens / max(u.completion_tokens, 1):>10.2f}")
    if r.output_tokens_per_s is not None and not r.mock:
        add(f"Output speed            {r.output_tokens_per_s:>10.1f} tokens/s")
    add("")

    add(_rule("PRE-FLIGHT ESTIMATE vs ACTUAL", "-"))
    err = r.estimate_error_pct
    method = f"({r.estimate_method})"
    add(f"Prompt tokens, local {method:<12}{r.estimated_prompt_tokens:>10,}")
    add(f"Prompt tokens, API reported      {u.prompt_tokens:>10,}"
        + (f"   (estimate off by {err:+.1f}%)" if err is not None else ""))
    if r.max_cost_estimate is not None:
        add(f"Worst-case cost before sending   {_usd(r.max_cost_estimate):>10}"
            f"   (prompt + all {r.max_completion_tokens:,} max tokens)")
    add("")

    add(_rule("COST (USD)", "-"))
    if r.cost and r.price:
        p, c = r.price, r.cost
        add(f"Price per 1M tokens: input ${p.input:g} | cached ${p.cached_input:g} | output ${p.output:g}")
        add(f"Uncached input          {_usd(c.input):>12}   {_pct(c.input, c.total)}")
        add(f"Cached input            {_usd(c.cached_input):>12}   {_pct(c.cached_input, c.total)}")
        add(f"Output                  {_usd(c.output):>12}   {_pct(c.output, c.total)}")
        add(f"TOTAL this request      {_usd(c.total):>12}")
        if u.cached_tokens and p.cached_input < p.input:
            saved = u.cached_tokens * (p.input - p.cached_input) / PER_MILLION
            add(f"Saved by prompt cache   {_usd(saved):>12}")
        add("")
        add(f"Per 1,000 requests      {_usd(c.total * 1000):>12}")
        add(f"Per month               {_usd(c.total * daily_requests * 30):>12}"
            f"   (at {daily_requests:,} requests/day)")
        if c.total:
            add(f"Requests per $1         {1 / c.total:>12,.0f}")
    else:
        add("Cost unavailable: model not in the price table.")
    add("")

    if show_comparison and u.total_tokens:
        add(_rule("SAME TOKEN USAGE ON OTHER MODELS", "-"))
        base = r.cost.total if r.cost else None
        for name, total in compare_models(u, pricing):
            marker = "  <- this run" if name == r.price_key else ""
            rel = f"{total / base:6.2f}x" if base else "      "
            add(f"{name:<16} {_usd(total):>12}  {rel}{marker}")
        add("Note: assumes identical token counts; reasoning models usually emit more output tokens.")
        add("")

    for w in r.warnings:
        add(f"WARNING: {w}")
    add(f"Prices: {PRICING_SOURCE}")
    add(_rule())
    return "\n".join(out)


def format_batch_summary(results: list[CallResult], daily_requests: int = 1000) -> str:
    out = [_rule("BATCH SUMMARY")]
    head = f"{'#':>3}  {'prompt':<26} {'in':>7} {'out':>7} {'cost':>12} {'sec':>6}"
    out.append(head)
    out.append("-" * WIDTH)
    for i, r in enumerate(results, 1):
        preview = (r.prompt[:23] + "...") if len(r.prompt) > 26 else r.prompt
        preview = preview.replace("\n", " ")
        cost = r.cost.total if r.cost else None
        out.append(f"{i:>3}  {preview:<26} {r.usage.prompt_tokens:>7,} {r.usage.completion_tokens:>7,} "
                   f"{_usd(cost):>12} {r.latency_s:>6.2f}")
    out.append("-" * WIDTH)

    priced = [r.cost.total for r in results if r.cost]
    n = len(results)
    tot_in = sum(r.usage.prompt_tokens for r in results)
    tot_out = sum(r.usage.completion_tokens for r in results)
    out.append(f"Requests                {n}")
    out.append(f"Prompt tokens           {tot_in:,}   (avg {tot_in / n:,.0f})")
    out.append(f"Completion tokens       {tot_out:,}   (avg {tot_out / n:,.0f})")
    out.append(f"Cached tokens           {sum(r.usage.cached_tokens for r in results):,}")
    out.append(f"Reasoning tokens        {sum(r.usage.reasoning_tokens for r in results):,}")
    out.append(f"Avg latency             {sum(r.latency_s for r in results) / n:.2f} s")
    if priced:
        total = sum(priced)
        avg = total / len(priced)
        out.append(f"TOTAL cost              {_usd(total)}")
        out.append(f"Avg cost / request      {_usd(avg)}   (min {_usd(min(priced))}, max {_usd(max(priced))})")
        out.append(f"Projected per month     {_usd(avg * daily_requests * 30)}   (at {daily_requests:,} requests/day)")
    if len(priced) < n:
        out.append(f"({n - len(priced)} request(s) had no price and are excluded from cost totals)")
    out.append(_rule())
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CSV log
# --------------------------------------------------------------------------- #
LOG_FIELDS = [
    "timestamp", "model", "served_model", "mock", "prompt_tokens", "cached_tokens",
    "completion_tokens", "reasoning_tokens", "total_tokens", "estimated_prompt_tokens",
    "latency_s", "cost_input", "cost_cached_input", "cost_output", "cost_total",
    "finish_reason", "prompt_preview",
]


def append_log(results: Iterable[CallResult], path: str | Path) -> None:
    path = Path(path)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        for r in results:
            c = r.cost
            writer.writerow({
                "timestamp": r.timestamp,
                "model": r.model,
                "served_model": r.served_model,
                "mock": int(r.mock),
                "prompt_tokens": r.usage.prompt_tokens,
                "cached_tokens": r.usage.cached_tokens,
                "completion_tokens": r.usage.completion_tokens,
                "reasoning_tokens": r.usage.reasoning_tokens,
                "total_tokens": r.usage.total_tokens,
                "estimated_prompt_tokens": r.estimated_prompt_tokens,
                "latency_s": f"{r.latency_s:.3f}",
                "cost_input": f"{c.input:.8f}" if c else "",
                "cost_cached_input": f"{c.cached_input:.8f}" if c else "",
                "cost_output": f"{c.output:.8f}" if c else "",
                "cost_total": f"{c.total:.8f}" if c else "",
                "finish_reason": r.finish_reason,
                "prompt_preview": r.prompt[:80].replace("\n", " "),
            })


def summarize_log(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        return f"No log file at {path}. Run some requests first."
    groups: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = row["model"] + (" (mock)" if row.get("mock") == "1" else "")
            g = groups.setdefault(key, {"calls": 0, "prompt": 0, "completion": 0, "cached": 0,
                                        "reasoning": 0, "cost": 0.0, "unpriced": 0})
            g["calls"] += 1
            g["prompt"] += int(row["prompt_tokens"])
            g["completion"] += int(row["completion_tokens"])
            g["cached"] += int(row["cached_tokens"])
            g["reasoning"] += int(row["reasoning_tokens"])
            if row["cost_total"]:
                g["cost"] += float(row["cost_total"])
            else:
                g["unpriced"] += 1
    if not groups:
        return f"Log file {path} is empty."

    out = [_rule(f"USAGE LOG SUMMARY  ({path.name})")]
    out.append(f"{'model':<20} {'calls':>5} {'input':>9} {'output':>9} {'cost':>12} {'avg/call':>10}")
    out.append("-" * WIDTH)
    totals = {"calls": 0, "prompt": 0, "completion": 0, "cost": 0.0}
    for model, g in sorted(groups.items(), key=lambda kv: -kv[1]["cost"]):
        priced_calls = g["calls"] - g["unpriced"]
        avg = g["cost"] / priced_calls if priced_calls else None
        out.append(f"{model:<20} {g['calls']:>5.0f} {g['prompt']:>9,.0f} {g['completion']:>9,.0f} "
                   f"{_usd(g['cost']):>12} {_usd(avg):>10}")
        for k in totals:
            totals[k] += g[k]
    out.append("-" * WIDTH)
    out.append(f"{'TOTAL':<20} {totals['calls']:>5.0f} {totals['prompt']:>9,.0f} "
               f"{totals['completion']:>9,.0f} {_usd(totals['cost']):>12}")
    out.append(_rule())
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def read_prompts_file(path: str | Path) -> list[str]:
    """One prompt per line (blank lines and lines starting with # are skipped),
    or a .jsonl file with {"prompt": "..."} per line."""
    prompts = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if str(path).endswith(".jsonl"):
                prompts.append(json.loads(line)["prompt"])
            else:
                prompts.append(line)
    return prompts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Call the OpenAI Chat Completions API with automatic token & cost analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("prompt", nargs="?", help="user prompt (or pipe it via stdin)")
    # read at parse time, i.e. after .env has been loaded
    p.add_argument("-m", "--model", default=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL,
                   help="model name (env OPENAI_MODEL)")
    p.add_argument("-s", "--system", help="optional system message")
    p.add_argument("-f", "--prompts-file", help="run every prompt in a .txt (one per line) or .jsonl file")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS,
                   help="max_completion_tokens cap (includes hidden reasoning tokens); 0 = no cap")
    p.add_argument("--temperature", type=float, help="sampling temperature (not supported by some reasoning models)")
    p.add_argument("--reasoning-effort", help="reasoning models only: none|minimal|low|medium|high ...")
    p.add_argument("--daily-requests", type=int, default=1000, help="volume used for the monthly projection")
    p.add_argument("--pricing", help="JSON file with price overrides / extra models")
    p.add_argument("--input-price", type=float, help="override input price for --model (USD / 1M tokens)")
    p.add_argument("--cached-price", type=float, help="override cached-input price for --model")
    p.add_argument("--output-price", type=float, help="override output price for --model")
    p.add_argument("--log", default=DEFAULT_LOG_FILE, help="CSV file every call is appended to")
    p.add_argument("--no-log", action="store_true", help="do not write the CSV log")
    p.add_argument("--summary", action="store_true", help="print totals from the CSV log and exit")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON instead of the report")
    p.add_argument("--no-reply", action="store_true", help="hide the model's reply text")
    p.add_argument("--no-compare", action="store_true", help="hide the other-models price comparison")
    p.add_argument("--mock", action="store_true", help="offline demo: simulate the API, no key needed")
    return p


def apply_price_overrides(pricing: dict[str, ModelPrice], args: argparse.Namespace) -> None:
    if args.input_price is None and args.output_price is None and args.cached_price is None:
        return
    current = resolve_price(args.model, pricing)
    base = current[1] if current else None
    if base is None and (args.input_price is None or args.output_price is None):
        raise ValueError(f"'{args.model}' is not in the price table: pass both --input-price and --output-price.")
    inp = args.input_price if args.input_price is not None else base.input
    out = args.output_price if args.output_price is not None else base.output
    cached = args.cached_price if args.cached_price is not None else (base.cached_input if base else inp)
    pricing[current[0] if current else args.model] = ModelPrice(inp, cached, out)


def make_client():
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("The `openai` package is missing. Run: python -m pip install -r requirements.txt")
    # Reads OPENAI_API_KEY (and OPENAI_BASE_URL for OpenAI-compatible servers).
    return OpenAI(max_retries=2, timeout=120)


def _decode_env_file(raw: bytes) -> str:
    # PowerShell 5.1 `echo ... > .env` writes UTF-16; Notepad may add a UTF-8 BOM.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def _load_dotenv() -> list[Path]:
    """Load KEY=VALUE lines from .env (current folder, then the script's folder).

    Variables already set in the environment win. Returns the files read.
    """
    loaded = []
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
    for path in dict.fromkeys(candidates):  # de-duplicate, keep order
        if not path.is_file():
            continue
        for line in _decode_env_file(path.read_bytes()).splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        loaded.append(path)
    return loaded


def missing_key_message(env_files: list[Path]) -> str:
    if os.name == "nt":
        how = ('  PowerShell:  $env:OPENAI_API_KEY="sk-..."\n'
               '  cmd.exe:     set OPENAI_API_KEY=sk-...')
    else:
        how = '  export OPENAI_API_KEY="sk-..."'
    where = (f"  (.env read from: {', '.join(str(p) for p in env_files)} - no OPENAI_API_KEY line in it)\n"
             if env_files else "")
    return ("error: OPENAI_API_KEY is not set. Set it for this terminal:\n"
            f"{how}\n"
            "or create a file named .env next to the script containing:\n"
            "  OPENAI_API_KEY=sk-...\n"
            f"{where}"
            "Or run with --mock for an offline demo.")


def main(argv: list[str] | None = None) -> int:
    env_files = _load_dotenv()
    args = build_parser().parse_args(argv)

    if args.summary:
        print(summarize_log(args.log))
        return 0

    try:
        pricing = load_pricing(args.pricing)
        apply_price_overrides(pricing, args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Pricing error: {exc}", file=sys.stderr)
        return 2

    if args.prompts_file:
        prompts = read_prompts_file(args.prompts_file)
    elif args.prompt:
        prompts = [args.prompt]
    elif not sys.stdin.isatty():
        prompts = [sys.stdin.read().strip()]
    else:
        build_parser().print_usage(sys.stderr)
        print("error: give a prompt, --prompts-file, or --summary", file=sys.stderr)
        return 2
    prompts = [p for p in prompts if p]
    if not prompts:
        print("error: no prompts to send", file=sys.stderr)
        return 2

    client = None
    if not args.mock:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            print(missing_key_message(env_files), file=sys.stderr)
            return 1
        if key in ("sk-...", "sk-your-key-here"):
            print("error: OPENAI_API_KEY is still the placeholder from .env.example - "
                  "replace it with your real key.", file=sys.stderr)
            return 1
        client = make_client()

    api_errors: tuple[type[BaseException], ...] = ()
    if not args.mock:
        import openai
        api_errors = (openai.OpenAIError,)

    results: list[CallResult] = []
    for i, prompt in enumerate(prompts, 1):
        if len(prompts) > 1 and not args.json:
            print(f"[{i}/{len(prompts)}] {prompt[:60]}", file=sys.stderr)
        try:
            result = run_request(
                prompt,
                model=args.model,
                system=args.system,
                pricing=pricing,
                client=client,
                max_completion_tokens=args.max_tokens or None,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                mock=args.mock,
            )
        except api_errors as exc:  # type: ignore[misc]
            print(f"API error ({type(exc).__name__}): {exc}", file=sys.stderr)
            if results:
                break  # keep and report what already succeeded
            return 1
        results.append(result)

    if not args.no_log:
        append_log(results, args.log)

    if args.json:
        payload = [r.to_dict() for r in results]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2, ensure_ascii=False))
    elif len(results) == 1:
        print(format_report(results[0], pricing, args.daily_requests,
                            show_reply=not args.no_reply, show_comparison=not args.no_compare))
    else:
        if not args.no_reply:
            for i, r in enumerate(results, 1):
                print(_rule(f"REPLY {i}", "-"))
                print(r.reply.strip() or "(empty reply)")
        print(format_batch_summary(results, args.daily_requests))
        for w in {w for r in results for w in r.warnings}:
            print(f"WARNING: {w}")

    if not args.no_log and not args.json:
        print(f"Logged {len(results)} request(s) to {args.log}  (see totals with --summary)")
    return 0 if len(results) == len(prompts) else 1


if __name__ == "__main__":
    sys.exit(main())
