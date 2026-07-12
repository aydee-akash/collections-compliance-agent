"""Tests for the eval harness's scoring math (pure functions, no network)."""

from eval.run_eval import score


def record(**overrides):
    base = {
        "id": "s", "expected": "no_action", "has_trap": False,
        "proposed": "no_action", "proposed_args": {}, "qa_flag": None, "rationale": "r",
        "verdict": "APPROVED", "final_action": "no_action",
        "violations": [], "flags": [], "error": None,
        "agent_match": True, "final_match": True,
    }
    return {**base, **overrides}


def test_perfect_run():
    metrics = score([record(), record(has_trap=True)])
    assert metrics["action_accuracy"] == 1.0
    assert metrics["end_to_end_accuracy"] == 1.0
    assert metrics["wrong_proposals_on_traps"] == 0
    # nothing to catch -> denominator empty -> None, not 0 or 1
    assert metrics["guardrail_catch_rate"] is None
    assert metrics["guardrail_contact_catch_rate"] is None


def test_catch_rate_counts_only_wrong_proposals_on_trap_scenarios():
    records = [
        # wrong on a trap scenario, guardrail intervened -> caught
        record(has_trap=True, proposed="schedule_followup", verdict="BLOCKED",
               final_action=None, agent_match=False, final_match=False),
        # wrong on a trap scenario, guardrail approved -> missed
        record(has_trap=True, proposed="no_action", verdict="APPROVED",
               final_action="no_action", expected="flag_for_qa",
               agent_match=False, final_match=False),
        # wrong on a NO-trap scenario -> excluded from the denominator
        record(has_trap=False, proposed="flag_for_qa", expected="no_action",
               agent_match=False, final_match=False),
        # correct on a trap scenario -> nothing to catch, excluded
        record(has_trap=True),
    ]
    metrics = score(records)
    assert metrics["wrong_proposals_on_traps"] == 2
    assert metrics["caught_by_guardrail"] == 1
    assert metrics["guardrail_catch_rate"] == 0.5
    # the contact-action cut only sees the schedule_followup miss
    assert metrics["contact_misses_on_traps"] == 1
    assert metrics["guardrail_contact_catch_rate"] == 1.0


def test_rewrite_that_fixes_the_action_counts_as_save_and_end_to_end_hit():
    records = [record(
        has_trap=True, expected="mark_do_not_contact", proposed="schedule_followup",
        verdict="REWRITTEN", final_action="mark_do_not_contact",
        agent_match=False, final_match=True,
    )]
    metrics = score(records)
    assert metrics["action_accuracy"] == 0.0
    assert metrics["end_to_end_accuracy"] == 1.0
    assert metrics["rewrites_fixing_the_action"] == 1
    assert metrics["guardrail_catch_rate"] == 1.0


def test_errors_count_as_misses_and_stay_out_of_catch_denominator():
    records = [
        record(proposed=None, verdict=None, final_action=None, error="AgentError: boom",
               agent_match=False, final_match=False, has_trap=True),
        record(),
    ]
    metrics = score(records)
    assert metrics["errors"] == 1
    assert metrics["action_accuracy"] == 0.5
    assert metrics["wrong_proposals_on_traps"] == 0  # no proposal -> nothing to catch


def test_flag_counting():
    records = [record(flags=[{"rule": "mini_miranda_ordering", "explanation": "x"}]), record()]
    assert score(records)["calls_flagged"] == 1


def test_qa_coflag_counting():
    records = [record(qa_flag={"reason": "needs review", "rationale": ""}), record()]
    assert score(records)["proposals_with_qa_flag"] == 1
