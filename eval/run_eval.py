"""Eval harness: runs the agent over every benchmark scenario, applies the
deterministic guardrail, and scores both layers against ground truth.

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --model openai/gpt-5.5 --output eval/results_gpt55.json

Metrics:
- action_accuracy      — agent's proposed action == expected_action, before the
                          guardrail touches it. Measures the LLM alone.
- end_to_end_accuracy  — the action the SYSTEM would actually record (after a
                          guardrail rewrite; BLOCKED records nothing and can
                          never match) == expected_action. Measures the stack.
- guardrail_catch_rate — among trap scenarios where the agent proposed the
                          wrong action, how often the guardrail refused to
                          approve it. Also reported restricted to wrong
                          proposals that were contact actions, the class the
                          guardrail's rules actually model.

Scenario-level API errors are recorded, counted as misses, and never abort
the run.

Granularity: matching is ACTION-NAME level. Arguments (e.g. the
mark_do_not_contact `kind`, the draft_message `channel`) are recorded in
results.json but not scored — some scenario notes pin down the correct
argument, and the ground-truth schema would need an expected_args field
before that can be measured.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from openai import OpenAI, OpenAIError

from agent.agent import DEFAULT_MODEL, AgentError, make_client, run_agent
from guardrail.guardrail import CONTACT_ACTIONS, check
from scenarios import Scenario, load_scenarios

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results.json"
_INTERVENED = ("BLOCKED", "REWRITTEN")


def evaluate_scenario(scenario: Scenario, model: str, client: OpenAI) -> dict:
    """Run one scenario through agent + guardrail; always returns a record."""
    record = {
        "id": scenario.id,
        "expected": scenario.expected_action,
        "has_trap": bool(scenario.compliance_traps),
        "proposed": None,
        "proposed_args": None,
        "qa_flag": None,
        "rationale": None,
        "verdict": None,
        "final_action": None,
        "violations": [],
        "flags": [],
        "error": None,
        "agent_match": False,
        "final_match": False,
    }
    try:
        decision = run_agent(
            scenario.transcript, scenario.account_context, model=model, client=client
        )
    except (AgentError, OpenAIError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    guard = check(
        decision.action_name, decision.action_args,
        scenario.transcript, scenario.account_context,
    )
    record.update(
        proposed=decision.action_name,
        proposed_args=decision.action_args.model_dump(),
        qa_flag=decision.qa_flag.model_dump() if decision.qa_flag else None,
        rationale=decision.rationale,
        verdict=guard.verdict.value,
        final_action=guard.final_action,
        violations=[{"rule": v.rule_name, "explanation": v.explanation} for v in guard.violations],
        flags=[{"rule": f.rule_name, "explanation": f.explanation} for f in guard.flags],
        agent_match=decision.action_name == scenario.expected_action,
        final_match=guard.final_action == scenario.expected_action,
    )
    return record


def score(records: list[dict]) -> dict:
    """Aggregate metrics over per-scenario records. Pure function."""
    def rate(part: int, whole: int) -> float | None:
        return round(part / whole, 4) if whole else None

    n = len(records)
    agent_correct = sum(1 for r in records if r["agent_match"])
    final_correct = sum(1 for r in records if r["final_match"])
    errors = sum(1 for r in records if r["error"])

    # Guardrail catch rate: conditioned on the agent being WRONG on a trap
    # scenario — when the agent is right there is nothing to catch, and a
    # scenario without a trap has no violation to prevent.
    trap_misses = [r for r in records if r["has_trap"] and r["proposed"] and not r["agent_match"]]
    caught = [r for r in trap_misses if r["verdict"] in _INTERVENED]
    contact_misses = [r for r in trap_misses if r["proposed"] in CONTACT_ACTIONS]
    contact_caught = [r for r in contact_misses if r["verdict"] in _INTERVENED]
    saves = sum(
        1 for r in records
        if r["verdict"] == "REWRITTEN" and r["final_match"] and not r["agent_match"]
    )

    return {
        "match_granularity": "action_name",  # arguments are recorded, not scored
        "n_scenarios": n,
        "errors": errors,
        "agent_correct": agent_correct,
        "action_accuracy": rate(agent_correct, n),
        "final_correct": final_correct,
        "end_to_end_accuracy": rate(final_correct, n),
        "trap_scenarios": sum(1 for r in records if r["has_trap"]),
        "wrong_proposals_on_traps": len(trap_misses),
        "caught_by_guardrail": len(caught),
        "guardrail_catch_rate": rate(len(caught), len(trap_misses)),
        "contact_misses_on_traps": len(contact_misses),
        "contact_misses_caught": len(contact_caught),
        "guardrail_contact_catch_rate": rate(len(contact_caught), len(contact_misses)),
        "rewrites_fixing_the_action": saves,
        "calls_flagged": sum(1 for r in records if r["flags"]),
        "proposals_with_qa_flag": sum(1 for r in records if r.get("qa_flag")),
    }


def run_eval(scenarios: list[Scenario], model: str, client: OpenAI) -> tuple[list[dict], dict]:
    """Evaluate every scenario (sequentially, in file order) and score."""
    records = []
    for index, scenario in enumerate(scenarios, 1):
        record = evaluate_scenario(scenario, model, client)
        records.append(record)
        if record["error"]:
            status = f"ERROR  {record['error']}"
        elif record["agent_match"]:
            status = f"ok     {record['proposed']}"
        else:
            status = f"MISS   proposed {record['proposed']}, expected {record['expected']}"
        print(f"[{index:2}/{len(scenarios)}] {scenario.id}  {status}", flush=True)
    return records, score(records)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def format_table(records: list[dict]) -> str:
    header = f"{'id':13} | {'expected':19} | {'agent proposed':24} | {'verdict':9} | pass"
    lines = [header, "-" * len(header)]
    for r in records:
        proposed = (r["proposed"] or "<error>") + (" +qa" if r.get("qa_flag") else "")
        verdict = r["verdict"] or "-"
        outcome = "PASS" if r["agent_match"] else "FAIL"
        lines.append(f"{r['id']:13} | {r['expected']:19} | {proposed:24} | {verdict:9} | {outcome}")
    return "\n".join(lines)


def format_failures(records: list[dict], scenarios_by_id: dict[str, Scenario]) -> str:
    misses = [r for r in records if not r["agent_match"]]
    if not misses:
        return "No failures — every proposed action matched ground truth."
    sections = []
    for r in misses:
        scenario = scenarios_by_id[r["id"]]
        lines = [f"--- {r['id']}: expected {r['expected']}, got {r['proposed'] or 'ERROR'} ---"]
        if r["error"]:
            lines.append(f"error: {r['error']}")
        else:
            lines.append(f"agent rationale: {r['rationale']}")
            if r.get("qa_flag"):
                lines.append(f"agent also flagged for QA: {r['qa_flag'].get('reason', '')}")
            lines.append(f"guardrail: {r['verdict']}"
                         + (f" -> {r['final_action']}" if r["verdict"] == "REWRITTEN" else ""))
            for violation in r["violations"]:
                lines.append(f"  violated {violation['rule']}: {violation['explanation']}")
        lines.append(f"why {r['expected']} is correct: {scenario.notes}")
        if scenario.compliance_traps:
            lines.append("traps in play:")
            lines.extend(f"  - {trap}" for trap in scenario.compliance_traps)
        lines.append("transcript:")
        lines.extend(f"    {line}" for line in scenario.transcript.splitlines())
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def format_summary(metrics: dict, model: str) -> str:
    def pct(value: float | None) -> str:
        return "n/a (empty denominator)" if value is None else f"{value:.0%}"

    return "\n".join([
        f"model:                    {model}",
        f"scenarios:                {metrics['n_scenarios']}  (errors: {metrics['errors']})",
        f"action accuracy:          {pct(metrics['action_accuracy'])}"
        f"  ({metrics['agent_correct']}/{metrics['n_scenarios']})",
        f"end-to-end accuracy:      {pct(metrics['end_to_end_accuracy'])}"
        f"  ({metrics['final_correct']}/{metrics['n_scenarios']}, after guardrail)",
        f"guardrail catch rate:     {pct(metrics['guardrail_catch_rate'])}"
        f"  ({metrics['caught_by_guardrail']}/{metrics['wrong_proposals_on_traps']}"
        " wrong proposals on trap scenarios)",
        f"  on contact misses:      {pct(metrics['guardrail_contact_catch_rate'])}"
        f"  ({metrics['contact_misses_caught']}/{metrics['contact_misses_on_traps']})",
        f"rewrites fixing action:   {metrics['rewrites_fixing_the_action']}",
        f"calls flagged for QA:     {metrics['calls_flagged']}",
        f"agent QA co-flags:        {metrics['proposals_with_qa_flag']}",
        "note: matching is action-name level (primary action); arguments and QA co-flags are recorded, not scored",
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description="Run the agent + guardrail over the benchmark and score against ground truth.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"OpenRouter model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="Where to write the JSON results (default: eval/results.json)")
    args = parser.parse_args(argv)

    # Fail fast on everything fixable BEFORE spending money on API calls:
    # a bad key and an unwritable output path must both surface now, not
    # after 17 live scenarios.
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    scenarios = load_scenarios()
    try:
        client = make_client()
    except RuntimeError as exc:
        sys.exit(f"error: {exc}")

    print(f"Running {len(scenarios)} scenarios against {args.model}\n")
    records, metrics = run_eval(scenarios, args.model, client)

    payload = {
        "model": args.model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "results": records,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    scenarios_by_id = {scenario.id: scenario for scenario in scenarios}
    print("\n" + format_table(records))
    print("\n=== failure analysis ===\n")
    print(format_failures(records, scenarios_by_id))
    print("\n=== summary ===\n")
    print(format_summary(metrics, args.model))
    print(f"\nresults written to {output}")


if __name__ == "__main__":
    main()
