"""Offline checks of the paper-run box: the budget hook, the usage log and the stop rule.

No Docker, no model calls. Run: .venv/bin/python -m pytest tests/test_box.py -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "docker" / "box"))
import box_usage  # noqa: E402
import budget_hook  # noqa: E402

HOOK = ROOT / "docker" / "box" / "budget_hook.py"


def transcript(tmp_path, tool_ids):
    path = tmp_path / "t.jsonl"
    lines = [json.dumps({"type": "user", "message": {"role": "user", "content": "go"}})]
    for i, tid in enumerate(tool_ids):
        lines.append(json.dumps({"type": "assistant", "message": {"role": "assistant", "id": f"m{i}", "content": [
            {"type": "text", "text": "x"}, {"type": "tool_use", "id": tid, "name": "Bash", "input": {}}]}}))
    path.write_text("\n".join(lines) + "\n")
    return path


def run_hook(event, budget):
    env = {**os.environ, "BOX_TOOL_BUDGET": str(budget)} if budget is not None else \
        {k: v for k, v in os.environ.items() if k != "BOX_TOOL_BUDGET"}
    return subprocess.run([sys.executable, str(HOOK)], input=json.dumps(event), capture_output=True, text=True, env=env)


def test_hook_allows_up_to_the_budget_and_denies_after(tmp_path):
    path = transcript(tmp_path, [f"t{i}" for i in range(4)])
    # The 5th call: present in the transcript or not, it is call number 5.
    assert run_hook({"transcript_path": str(path), "tool_use_id": "t5"}, 5).returncode == 0
    denied = run_hook({"transcript_path": str(path), "tool_use_id": "t5"}, 4)
    assert denied.returncode == 2 and "budget used up" in denied.stderr.lower()
    path = transcript(tmp_path, [f"t{i}" for i in range(5)])
    assert run_hook({"transcript_path": str(path), "tool_use_id": "t4"}, 5).returncode == 0  # already logged, not double counted


def test_hook_counts_parallel_calls_and_repeated_lines_once(tmp_path):
    path = tmp_path / "t.jsonl"
    msg = {"role": "assistant", "id": "m1", "content": [{"type": "tool_use", "id": "a"}, {"type": "tool_use", "id": "b"}]}
    path.write_text("\n".join(json.dumps({"type": "assistant", "message": msg}) for _ in range(3)) + "\n")
    assert budget_hook.decide({"transcript_path": str(path), "tool_use_id": "c"}, 3) == (True, 3)
    assert budget_hook.decide({"transcript_path": str(path), "tool_use_id": "c"}, 2) == (False, 3)


def test_hook_fails_closed_without_a_budget_or_a_readable_transcript(tmp_path):
    assert run_hook({"tool_use_id": "x"}, None).returncode == 2
    assert run_hook({"transcript_path": str(tmp_path / "missing.jsonl"), "tool_use_id": "x"}, 1).returncode == 0
    assert run_hook({"transcript_path": str(tmp_path / "missing.jsonl"), "tool_use_id": "x"}, 0).returncode == 2


def stream(requests, model="claude-opus-5-5", result=None):
    lines = [json.dumps({"type": "system", "subtype": "init", "model": model})]
    for i, (usage, tools) in enumerate(requests):
        content = [{"type": "tool_use", "id": f"{i}-{k}"} for k in range(tools)] or [{"type": "text", "text": "ok"}]
        message = {"id": f"msg{i}", "model": model, "usage": usage, "content": content}
        lines += [json.dumps({"type": "assistant", "message": message})] * 2  # repeated per block
    if result:
        lines.append(json.dumps({"type": "result", **result}))
    return lines


def test_usage_dedupes_requests_and_prices_them():
    usage = {"input_tokens": 1000, "cache_read_input_tokens": 50_000, "cache_creation_input_tokens": 2000,
             "output_tokens": 500}
    summary = box_usage.summarize(stream([(usage, 1), (usage, 2)]))
    assert summary["requests"] == 2 and summary["tool_calls"] == 3
    one = (1000 * 4 + 2000 * 5 + 50_000 * 0.20 + 500 * 20) / 1e6
    assert summary["cost_usd_list_price"] == pytest.approx(2 * one, abs=1e-4)


def test_haiku_long_prompts_pay_the_higher_price_counting_cached_tokens():
    short = {"input_tokens": 10, "cache_read_input_tokens": 99_000, "cache_creation_input_tokens": 0, "output_tokens": 100}
    long = {**short, "cache_read_input_tokens": 101_000}
    cheap = box_usage.summarize(stream([(short, 1)], model="claude-haiku-5-5"))["cost_usd_list_price"]
    dear = box_usage.summarize(stream([(long, 1)], model="claude-haiku-5-5"))["cost_usd_list_price"]
    assert dear > 4.5 * cheap


def test_one_hour_cache_writes_cost_more():
    base = {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 1_000_000, "output_tokens": 0}
    five = box_usage.request_cost("claude-opus-5-5", base)
    hour = box_usage.request_cost("claude-opus-5-5", {**base, "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000,
                                                                                 "ephemeral_5m_input_tokens": 0}})
    assert (five, hour) == (pytest.approx(5.0), pytest.approx(8.0))


def test_unknown_model_is_an_error_not_free():
    with pytest.raises(KeyError):
        box_usage.price_row("claude-mystery-9", 10)


def test_usage_limit_is_recognised_as_void():
    summary = box_usage.summarize(stream([], result={"subtype": "error", "is_error": True,
                                                      "result": "Claude usage limit reached. Resets at 5pm."}))
    assert box_usage.usage_limit_hit(summary)
    ok = box_usage.summarize(stream([], result={"subtype": "success", "is_error": False, "result": "done, 30% chance"}))
    assert not box_usage.usage_limit_hit(ok)


def test_stop_rule():
    assert box_usage.may_start(0, 100, 10)[0]
    assert not box_usage.may_start(80, 100, 1)[0]            # at 80% of the approved amount
    assert not box_usage.may_start(50, 100, 41)[0]           # next attempt > 80% of the 50 left
    assert box_usage.may_start(50, 100, 40)[0]
    assert not box_usage.may_start(0, 0, 1)[0]


def test_ledger_sums(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    box_usage.append_ledger(ledger, {"name": "a", "cost_usd_list_price": 1.5})
    box_usage.append_ledger(ledger, {"name": "b", "cost_usd_list_price": 2.25})
    assert box_usage.ledger_spent(ledger) == pytest.approx(3.75)
    assert box_usage.ledger_spent(tmp_path / "none.jsonl") == 0.0


def test_a_run_counts_as_finished_only_with_the_runners_own_record(tmp_path):
    import box_run
    private = tmp_path / "private"
    private.mkdir()
    assert not box_run.finished_run(private)
    (private / "solver_usage.json").write_text(json.dumps({"graphs_run": 10, "tunes_run": 0}))
    assert not box_run.finished_run(private)  # the solver's counter is not a finish record
    (private / "status.json").write_text(json.dumps({"graphs_run": 10}))
    assert not box_run.finished_run(private)
    (private / "status.json").write_text(json.dumps({"started": 1, "exit_code": 0, "void": "machine slept 60 s"}))
    assert not box_run.finished_run(private)
    (private / "status.json").write_text(json.dumps({"started": 1, "exit_code": 0, "void": None}))
    assert box_run.finished_run(private)


def test_the_solver_never_writes_the_runners_status_file():
    compose = (ROOT / "docker" / "compose_box.yml").read_text()
    assert "/private/solver_usage.json" in compose and "/private/status.json" not in compose


def test_credit_exhausted_is_a_void_not_a_score():
    out = box_usage.summarize(stream([], result={"subtype": "error", "is_error": True,
                                                  "result": "API Error: 400 Your credit balance is too low to access the Anthropic API."}))
    assert box_usage.credit_exhausted(out)
    ok = box_usage.summarize(stream([], result={"subtype": "success", "is_error": False, "result": "done; billing fine"}))
    assert not box_usage.credit_exhausted(ok)
    import box_run
    assert box_run.void_reason({"exit_code": 1}, out) == "API credit exhausted"


def test_in_flight_estimates_cover_the_observed_maximum():
    import box_run
    assert box_run.in_flight_high("claude-opus-5-5", 120) >= 3.63 * 1.2   # highest Opus 120 cost seen in the core runs
    assert box_run.in_flight_high("claude-opus-5-5", 60) >= 1.82 * 1.2
    assert box_run.in_flight_high("claude-fable-5-2", 120) >= 2 * box_run.in_flight_high("claude-opus-5-5", 120)
    assert box_run.in_flight_high("claude-mystery-9", 120) == 25.0      # unknown model: very conservative


def credit_out_stream():
    """What the CLI wrote when the credit ran out on Nov 16: a <synthetic> assistant message, then an error result."""
    lines = stream([({"input_tokens": 100, "output_tokens": 10}, 1)])
    lines.append(json.dumps({"type": "assistant", "message": {"id": "syn", "model": "<synthetic>", "usage": {
        "input_tokens": 0, "output_tokens": 0}, "content": [{"type": "text", "text": "Credit balance is too low"}]}}))
    lines.append(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Credit balance is too low"}))
    return lines


def test_synthetic_credit_message_prices_at_zero_and_is_a_void():
    out = box_usage.summarize(credit_out_stream())
    assert box_usage.credit_exhausted(out)
    import box_run
    assert box_run.void_reason({"exit_code": 1}, out) == "API credit exhausted"


def test_api_batch_halts_cleanly_when_credit_runs_out(tmp_path, monkeypatch, capsys):
    """Nov 24: simulated, no API call. The first run reports no credit; no later run may start, the batch must end."""
    import box_run
    schedule = tmp_path / "s.csv"
    schedule.write_text("name,instance,reports_seed,hint,model,budget\n"
                        + "".join(f"t{i},candidate_14,1,none,claude-haiku-5-5,120\n" for i in range(3)))
    token = tmp_path / "key.env"
    token.write_text("ANTHROPIC_API_KEY=x\n")
    monkeypatch.setattr(box_run, "TOKEN_FILE", token)
    monkeypatch.setattr(box_run, "folders", lambda name: (tmp_path / "attempts" / name, tmp_path / "private" / name))
    for name, value in {"control": {}, "machine_ok": (True, ""), "heat_ok": True, "online": True, "docker_ok": True}.items():
        monkeypatch.setattr(box_run, name, lambda *a, v=value, **k: v)
    monkeypatch.setattr(box_run.time, "sleep", lambda s: None)
    monkeypatch.setattr(box_run, "prepare", lambda name, *a, **k: (tmp_path / "private" / name).mkdir(parents=True))
    started, set_aside = [], []
    monkeypatch.setattr(box_run, "set_aside", set_aside.append)

    def fake_run(name, model, budget, approved, ledger, billing):
        started.append(name)
        return {"void": box_run.void_reason({"exit_code": 1}, box_usage.summarize(credit_out_stream())),
                "cost_usd_list_price": 0.0}
    monkeypatch.setattr(box_run, "run", fake_run)
    box_run.batch(str(schedule), approved=100.0, parallel=1, ledger=str(tmp_path / "ledger.jsonl"), billing="api")
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert started == ["t0"]
    assert set_aside == ["t0"]
    assert any(e["event"] == "batch halted" and e["why"] == "API credit exhausted" for e in logs)
    assert logs[-1]["event"] == "batch done"
    assert not (tmp_path / "ledger.jsonl").exists()
