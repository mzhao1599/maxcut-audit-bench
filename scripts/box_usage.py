#!/usr/bin/env python3
"""Per-attempt usage from the CLI's stream-json output, a batch ledger, and the spend stop rule.

    python scripts/box_usage.py summarize STREAM.jsonl          # one attempt's usage as JSON
    python scripts/box_usage.py ledger LEDGER.jsonl --approved-usd 430

Usage is read from each assistant message's `usage` (one API request per message id, the last
value kept, since the stream can repeat a message once per content block). Cost is the list-price
API equivalent, from https://platform.claude.com/docs/en/about-claude/pricing (read Nov 10, 2026).
On the subscription route no money is charged; the dollars measure usage against what Max approved.

Stop rule (rules.md, the gate on spending against a cap): never start an attempt once spend has
reached 80% of the approved amount, or when the next attempt's worst expected cost is more than
80% of what is left.
"""
import argparse
import json
import sys
from pathlib import Path

# $/MTok: input, 5-minute cache write, 1-hour cache write, cache read, output.
PRICES = {
    "claude-opus-5-5": (4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-sonnet-5-5": (2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
    "claude-haiku-5-5-long": (0.50, 0.625, 1.00, 0.05, 2.50),
    "claude-fable-5-2": (8.00, 10.00, 16.00, 0.20, 40.00),
    "claude-fable-5-1": (10.00, 12.50, 20.00, 0.25, 50.00),
}
HAIKU_LONG_PROMPT = 100_000  # cached tokens count toward it
STOP_SHARE = 0.8


def price_row(model, prompt_tokens):
    if model == "<synthetic>":  # the CLI's own placeholder message (e.g. an API error); no request was billed
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    base = next((key for key in PRICES if model and model.startswith(key) and not key.endswith("-long")), None)
    if base is None:
        raise KeyError(f"no price for model {model!r}")
    if base == "claude-haiku-5-5" and prompt_tokens > HAIKU_LONG_PROMPT:
        return PRICES["claude-haiku-5-5-long"]
    return PRICES[base]


def request_cost(model, usage):
    cache = usage.get("cache_creation") or {}
    write_1h = cache.get("ephemeral_1h_input_tokens") or 0
    write_total = usage.get("cache_creation_input_tokens") or 0
    write_5m = cache.get("ephemeral_5m_input_tokens", write_total - write_1h) or 0
    fresh, read, out = (usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "output_tokens"))
    p = price_row(model, fresh + read + write_total)
    return (fresh * p[0] + write_5m * p[1] + write_1h * p[2] + read * p[3] + out * p[4]) / 1e6


def summarize(lines):
    """Usage of one attempt from stream-json lines. Safe on a stream cut off mid-way."""
    model, requests, tool_ids, result = None, {}, set(), None
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            model = event.get("model") or model
        elif kind == "assistant":
            message = event.get("message") or {}
            model = message.get("model") or model
            key = message.get("id") or f"anon{len(requests)}"
            if message.get("usage"):
                requests[key] = (message.get("model") or model, message["usage"])
            for block in message.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_ids.add(block.get("id") or f"anon{len(tool_ids)}")
        elif kind == "result":
            result = event
    totals = {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 0}
    cost, long_prompts = 0.0, 0
    for request_model, usage in requests.values():
        for key in totals:
            totals[key] += usage.get(key) or 0
        prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        long_prompts += prompt > HAIKU_LONG_PROMPT
        cost += request_cost(request_model or model, usage)
    summary = {"model": model, "requests": len(requests), "tool_calls": len(tool_ids), **totals,
               "requests_over_100k": long_prompts, "cost_usd_list_price": round(cost, 4)}
    # Streamed messages carry only an early output count (thinking and most output are missing), so the sum above
    # undercounts output. The result event's modelUsage has the full totals; use it whenever the run finished.
    model_usage = (result or {}).get("modelUsage") or {}
    if model_usage:
        summary["output_tokens"] = sum(u.get("outputTokens") or 0 for u in model_usage.values())
        summary["cost_usd_list_price"] = round(sum(u.get("costUSD") or 0 for u in model_usage.values()), 4)
        summary["cost_source"] = "cli_model_usage"
    else:
        summary["cost_source"] = "stream_sum_lower_bound"
    if result:
        summary.update({"result_subtype": result.get("subtype"), "is_error": bool(result.get("is_error")),
                        "num_turns": result.get("num_turns"), "cli_reported_cost_usd": result.get("total_cost_usd"),
                        "result_text_tail": str(result.get("result") or "")[-400:]})
    return summary


CREDIT_WORDS = ("credit balance is too low", "credit balance", "insufficient credit", "billing", "purchase credits")


def credit_exhausted(summary):
    """The API key ran out of credit (Nov 15, API-billed runs): void the run and stop the batch, never score it 0."""
    text = (summary.get("result_text_tail") or "").lower()
    return bool(summary.get("is_error")) and any(word in text for word in CREDIT_WORDS)


def usage_limit_hit(summary):
    """The plan's usage limit, not the agent, ended the attempt: void it and pause the batch."""
    text = (summary.get("result_text_tail") or "").lower()
    return bool(summary.get("is_error")) and any(w in text for w in ("usage limit", "rate limit", "limit reached"))


def ledger_spent(ledger_path):
    path = Path(ledger_path)
    if not path.exists():
        return 0.0
    return sum(json.loads(line).get("cost_usd_list_price", 0.0) for line in path.read_text().splitlines() if line.strip())


def may_start(spent, approved, next_worst):
    """(allowed, reason) under the stop rule."""
    if approved <= 0:
        return False, "no approved amount"
    if spent >= STOP_SHARE * approved:
        return False, f"spent ${spent:.2f}, at or past 80% of the approved ${approved:.2f}"
    left = approved - spent
    if next_worst > STOP_SHARE * left:
        return False, f"next attempt may cost ${next_worst:.2f}, more than 80% of the ${left:.2f} left"
    return True, f"spent ${spent:.2f} of ${approved:.2f}"


def append_ledger(ledger_path, row):
    with open(ledger_path, "a") as ledger:
        ledger.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("summarize")
    one.add_argument("stream")
    led = sub.add_parser("ledger")
    led.add_argument("ledger")
    led.add_argument("--approved-usd", type=float, required=True)
    led.add_argument("--next-worst-usd", type=float, default=0.0)
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(summarize(Path(args.stream).read_text().splitlines()), indent=2))
    else:
        allowed, reason = may_start(ledger_spent(args.ledger), args.approved_usd, args.next_worst_usd)
        print(json.dumps({"may_start": allowed, "reason": reason}))
        sys.exit(0 if allowed else 1)


if __name__ == "__main__":
    main()
