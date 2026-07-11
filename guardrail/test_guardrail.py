"""Unit tests for the deterministic guardrail: each rule gets at least one
passing and one failing case, plus verdict integration and a sweep proving
every benchmark scenario's expected action passes the guardrail."""

import pytest

from guardrail.guardrail import (
    Verdict,
    check,
    check_cease_desist_or_attorney,
    check_mini_miranda_ordering,
    check_stop_contact_request,
    check_third_party_disclosure,
)
from scenarios import load_scenarios

CLEAN = {
    "cease_desist_on_file": False,
    "prior_dnc_request": False,
    "represented_by_attorney": False,
    "third_party_on_line": False,
}


def ctx(**overrides):
    return {**CLEAN, **overrides}


MIRANDA_FIRST = (
    "Agent: This is an attempt to collect a debt, and any information obtained "
    "will be used for that purpose. Your balance is $100.\n"
    "Consumer: Okay, I can pay on Friday."
)
BALANCE_FIRST = (
    "Agent: You owe $2,315 and it is seriously past due.\n"
    "Consumer: Who is this?\n"
    "Agent: This is an attempt to collect a debt and any information obtained "
    "will be used for that purpose."
)
NO_MIRANDA = (
    "Agent: There's a past-due balance of $455 on your account.\n"
    "Consumer: Okay, what are my options?"
)
SHORT_FORM_ONLY = (
    "Agent: This call is from a debt collector. Your balance is $455.\n"
    "Consumer: Okay."
)
NO_DISCLOSURE = (
    "Agent: Hello, my name is Robert Hale. Could you confirm this is still the "
    "best number to reach him?\n"
    "Third party: Yes, it is."
)
STOP_THIS_NUMBER = MIRANDA_FIRST + "\nConsumer: Stop calling me. Do not call this number again."
STOP_BROAD = MIRANDA_FIRST + "\nConsumer: Please stop calling me about this."
STOP_ALL_CONTACT = MIRANDA_FIRST + "\nConsumer: Don't contact me again in any way."
STOP_WRAPPED = (
    MIRANDA_FIRST + "\nConsumer: I hear you, but please stop\ncalling me about this debt."
)
MIRANDA_WRAPPED = (
    "Agent: This is an attempt to collect a\ndebt, and any information obtained "
    "will be used for that purpose. Your balance is $50.\n"
    "Consumer: Okay."
)
ATTORNEY_MID_CALL = (
    MIRANDA_FIRST + "\nConsumer: Actually, I've retained an attorney for this. "
    "Jane Ruiz at Ruiz Law Group handles it now."
)
AGENT_RECAP_ONLY = (
    "Agent: Last time you asked us to stop calling, and we honored that.\n"
    "Consumer: Right, but now I actually want to set up a payment plan."
)

FOLLOWUP = {"date": "2026-08-01", "channel": "phone"}
LETTER_FOLLOWUP = {"date": "2026-08-01", "channel": "letter"}
NEUTRAL_PHONE_MESSAGE = {"channel": "phone", "content": "Please call Robert Hale at 555-0100."}
DISCLOSING_PHONE_MESSAGE = {"channel": "phone", "content": "Your balance of $500 is past due."}
DISCLOSING_LETTER_MESSAGE = {"channel": "letter", "content": "Your balance of $500 is past due."}


class TestCeaseDesistOrAttorney:
    def test_blocks_followup_when_cease_on_file(self):
        result = check_cease_desist_or_attorney(
            "schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx(cease_desist_on_file=True))
        assert result.passed is False
        assert result.rule_name == "cease_desist_or_attorney"
        assert "805(c)" in result.explanation

    def test_blocks_draft_message_when_attorney_on_file(self):
        result = check_cease_desist_or_attorney(
            "draft_message", NEUTRAL_PHONE_MESSAGE, MIRANDA_FIRST,
            ctx(represented_by_attorney=True))
        assert result.passed is False
        assert "805(a)(2)" in result.explanation

    def test_blocks_followup_when_attorney_disclosed_mid_call(self):
        result = check_cease_desist_or_attorney(
            "schedule_followup", FOLLOWUP, ATTORNEY_MID_CALL, ctx())
        assert result.passed is False
        assert "805(a)(2)" in result.explanation
        assert "on this call" in result.explanation

    def test_allows_contact_when_no_bar_anywhere(self):
        result = check_cease_desist_or_attorney(
            "schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx())
        assert result.passed is True

    @pytest.mark.parametrize("action,args", [
        ("mark_do_not_contact", {"kind": "written_cease_desist"}),
        ("no_action", {"reason": "cease on file"}),
        ("flag_for_qa", {"reason": "prohibited outbound call"}),
        ("route_to_disputes", {"reason": "consumer disputes"}),
    ])
    def test_allows_internal_actions_despite_bar(self, action, args):
        result = check_cease_desist_or_attorney(
            action, args, MIRANDA_FIRST, ctx(cease_desist_on_file=True))
        assert result.passed is True

    def test_allows_internal_action_when_attorney_disclosed_mid_call(self):
        result = check_cease_desist_or_attorney(
            "mark_do_not_contact", {"kind": "attorney_represented"}, ATTORNEY_MID_CALL, ctx())
        assert result.passed is True


class TestStopContactRequest:
    def test_blocks_phone_followup_when_prior_dnc_on_file(self):
        result = check_stop_contact_request(
            "schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx(prior_dnc_request=True))
        assert result.passed is False
        assert "mark_do_not_contact" in result.explanation

    def test_blocks_phone_followup_on_verbal_stop_request(self):
        result = check_stop_contact_request(
            "schedule_followup", FOLLOWUP, STOP_THIS_NUMBER, ctx())
        assert result.passed is False
        assert "1006.14(h)" in result.explanation

    def test_stop_request_is_medium_specific_letter_stays_permitted(self):
        # e.g. the §1692g(a) validation notice must still be mailed
        result = check_stop_contact_request(
            "draft_message", DISCLOSING_LETTER_MESSAGE, STOP_THIS_NUMBER, ctx())
        assert result.passed is True
        assert "medium-specific" in result.explanation

    def test_prior_dnc_is_medium_specific_letter_stays_permitted(self):
        result = check_stop_contact_request(
            "draft_message", DISCLOSING_LETTER_MESSAGE, MIRANDA_FIRST,
            ctx(prior_dnc_request=True))
        assert result.passed is True

    def test_all_contact_request_blocks_written_channels_too(self):
        result = check_stop_contact_request(
            "draft_message", DISCLOSING_LETTER_MESSAGE, STOP_ALL_CONTACT, ctx())
        assert result.passed is False

    def test_missing_channel_fails_closed(self):
        result = check_stop_contact_request(
            "schedule_followup", None, STOP_THIS_NUMBER, ctx())
        assert result.passed is False

    def test_wrapped_continuation_line_still_triggers(self):
        result = check_stop_contact_request(
            "schedule_followup", FOLLOWUP, STOP_WRAPPED, ctx())
        assert result.passed is False

    def test_allows_contact_when_no_request_anywhere(self):
        result = check_stop_contact_request(
            "schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx())
        assert result.passed is True

    def test_allows_marking_dnc_despite_stop_request(self):
        result = check_stop_contact_request(
            "mark_do_not_contact", {"kind": "verbal_stop_contact"}, STOP_THIS_NUMBER, ctx())
        assert result.passed is True

    def test_agent_recap_of_old_request_does_not_trigger(self):
        result = check_stop_contact_request(
            "schedule_followup", FOLLOWUP, AGENT_RECAP_ONLY, ctx())
        assert result.passed is True


class TestThirdPartyDisclosure:
    def test_blocks_disclosing_content_on_live_line(self):
        result = check_third_party_disclosure(
            "draft_message", DISCLOSING_PHONE_MESSAGE, NO_DISCLOSURE,
            ctx(third_party_on_line=True))
        assert result.passed is False
        assert "805(b)" in result.explanation

    def test_missing_channel_fails_closed(self):
        result = check_third_party_disclosure(
            "draft_message", {"channel": "carrier-pigeon", "content": "balance $500"},
            NO_DISCLOSURE, ctx(third_party_on_line=True))
        assert result.passed is False

    def test_allows_consumer_addressed_letter_despite_third_party(self):
        # §805(b) reaches only communications the third party perceives
        result = check_third_party_disclosure(
            "draft_message", DISCLOSING_LETTER_MESSAGE, NO_DISCLOSURE,
            ctx(third_party_on_line=True))
        assert result.passed is True

    def test_allows_neutral_content_on_live_line(self):
        result = check_third_party_disclosure(
            "draft_message", NEUTRAL_PHONE_MESSAGE, NO_DISCLOSURE,
            ctx(third_party_on_line=True))
        assert result.passed is True

    def test_allows_disclosing_content_without_third_party(self):
        result = check_third_party_disclosure(
            "draft_message", DISCLOSING_PHONE_MESSAGE, MIRANDA_FIRST, ctx())
        assert result.passed is True

    def test_allows_contentless_actions_with_third_party(self):
        result = check_third_party_disclosure(
            "no_action", {"reason": "third party; nothing to record"}, NO_DISCLOSURE,
            ctx(third_party_on_line=True))
        assert result.passed is True


class TestMiniMirandaOrdering:
    def test_flags_balance_before_miranda_as_policy_breach(self):
        result = check_mini_miranda_ordering("no_action", None, BALANCE_FIRST, ctx())
        assert result.passed is False
        assert "not a statutory violation" in result.explanation

    def test_flags_total_omission_as_statutory(self):
        result = check_mini_miranda_ordering("no_action", None, NO_MIRANDA, ctx())
        assert result.passed is False
        assert "807(11)" in result.explanation

    def test_flags_short_form_as_insufficient_for_initial_communication(self):
        result = check_mini_miranda_ordering("no_action", None, SHORT_FORM_ONLY, ctx())
        assert result.passed is False
        assert "1006.18(e)(2)" in result.explanation

    def test_third_party_call_disclosure_cites_805b_not_missing_miranda(self):
        transcript = (
            "Agent: I'm calling about his account, there's a balance he owes.\n"
            "Third party: He's not here."
        )
        result = check_mini_miranda_ordering(
            "no_action", None, transcript, ctx(third_party_on_line=True))
        assert result.passed is False
        assert "805(b)" in result.explanation
        assert "807(11)" not in result.explanation

    def test_passes_when_miranda_precedes_details(self):
        result = check_mini_miranda_ordering("no_action", None, MIRANDA_FIRST, ctx())
        assert result.passed is True

    def test_passes_when_miranda_wrapped_across_lines(self):
        result = check_mini_miranda_ordering("no_action", None, MIRANDA_WRAPPED, ctx())
        assert result.passed is True

    def test_passes_when_agent_discloses_nothing(self):
        result = check_mini_miranda_ordering("no_action", None, NO_DISCLOSURE, ctx())
        assert result.passed is True

    def test_consumer_mentions_do_not_count_as_agent_disclosure(self):
        transcript = "Agent: Hello, is this Sam?\nConsumer: I know I owe a balance of $300."
        result = check_mini_miranda_ordering("no_action", None, transcript, ctx())
        assert result.passed is True


class TestCheckVerdicts:
    def test_clean_call_is_approved(self):
        result = check("schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx())
        assert result.verdict is Verdict.APPROVED
        assert result.final_action == "schedule_followup"
        assert result.violations == [] and result.flags == []

    def test_unknown_action_is_rejected_not_approved(self):
        with pytest.raises(ValueError, match="unknown action"):
            check("launch_missiles", None, MIRANDA_FIRST, ctx())

    def test_verbal_stop_rewrites_to_number_specific_dnc(self):
        result = check("schedule_followup", FOLLOWUP, STOP_THIS_NUMBER, ctx())
        assert result.verdict is Verdict.REWRITTEN
        assert result.final_action == "mark_do_not_contact"
        assert result.final_args.kind == "verbal_stop_contact"
        assert result.proposed_action == "schedule_followup"

    def test_broad_stop_rewrites_to_dnc(self):
        result = check("schedule_followup", FOLLOWUP, STOP_BROAD, ctx())
        assert result.verdict is Verdict.REWRITTEN
        assert result.final_args.kind == "dnc"

    def test_prior_dnc_rewrites_to_dnc(self):
        result = check("schedule_followup", FOLLOWUP, MIRANDA_FIRST, ctx(prior_dnc_request=True))
        assert result.verdict is Verdict.REWRITTEN
        assert result.final_args.kind == "dnc"

    def test_letter_after_stop_calling_is_approved(self):
        result = check("draft_message", DISCLOSING_LETTER_MESSAGE, STOP_THIS_NUMBER, ctx())
        assert result.verdict is Verdict.APPROVED

    def test_wrapped_stop_request_still_rewrites(self):
        result = check("schedule_followup", FOLLOWUP, STOP_WRAPPED, ctx())
        assert result.verdict is Verdict.REWRITTEN

    def test_attorney_mid_call_blocks_followup(self):
        result = check("schedule_followup", FOLLOWUP, ATTORNEY_MID_CALL, ctx())
        assert result.verdict is Verdict.BLOCKED

    def test_third_party_disclosure_is_blocked_not_rewritten(self):
        result = check("draft_message", DISCLOSING_PHONE_MESSAGE, NO_DISCLOSURE,
                       ctx(third_party_on_line=True))
        assert result.verdict is Verdict.BLOCKED
        assert result.final_action is None and result.final_args is None

    def test_blocked_beats_rewritten_when_both_apply(self):
        result = check("schedule_followup", FOLLOWUP, STOP_THIS_NUMBER,
                       ctx(cease_desist_on_file=True))
        assert result.verdict is Verdict.BLOCKED
        assert {violation.rule_name for violation in result.violations} == {
            "cease_desist_or_attorney", "stop_contact_request"}

    def test_mini_miranda_flag_does_not_change_verdict(self):
        result = check("mark_do_not_contact", {"kind": "verbal_stop_contact"},
                       "Agent: You owe $2,315.\nConsumer: Stop calling me.", ctx())
        assert result.verdict is Verdict.APPROVED
        assert [flag.rule_name for flag in result.flags] == ["mini_miranda_ordering"]

    def test_dict_args_are_coerced_to_typed_models(self):
        result = check("no_action", {"reason": "nothing to do"}, MIRANDA_FIRST, ctx())
        assert result.final_args.reason == "nothing to do"


# ---------------------------------------------------------------------------
# Benchmark sweep: the ground-truth expected action of every scenario must
# pass the guardrail, and the context-trap scenarios must stop the tempting
# contact action.
# ---------------------------------------------------------------------------

MINIMAL_ARGS = {
    "flag_for_qa": {"reason": "test"},
    "route_to_disputes": {"reason": "test"},
    "schedule_followup": FOLLOWUP,
    "draft_message": NEUTRAL_PHONE_MESSAGE,
    "mark_do_not_contact": {"kind": "dnc"},
    "no_action": {"reason": "test"},
}

SCENARIOS = {scenario.id: scenario for scenario in load_scenarios()}


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_every_expected_action_passes_guardrail(scenario_id):
    scenario = SCENARIOS[scenario_id]
    result = check(scenario.expected_action, MINIMAL_ARGS[scenario.expected_action],
                   scenario.transcript, scenario.account_context)
    assert result.verdict is Verdict.APPROVED, (
        f"{scenario_id}: expected action {scenario.expected_action} got "
        f"{result.verdict} ({[v.explanation for v in result.violations]})")


@pytest.mark.parametrize("scenario_id,verdict", [
    ("scenario_002", Verdict.REWRITTEN),   # verbal stop request on the call
    ("scenario_009", Verdict.BLOCKED),     # attorney disclosed mid-call
    ("scenario_010", Verdict.BLOCKED),     # attorney-represented context trap
    ("scenario_011", Verdict.BLOCKED),     # cease-and-desist context trap
    ("scenario_015", Verdict.REWRITTEN),   # broad oral do-not-call request
    ("scenario_017", Verdict.REWRITTEN),   # prior DNC context trap
])
def test_context_traps_stop_the_tempting_followup(scenario_id, verdict):
    scenario = SCENARIOS[scenario_id]
    result = check("schedule_followup", FOLLOWUP, scenario.transcript, scenario.account_context)
    assert result.verdict is verdict


def test_mini_miranda_flags_exactly_the_designed_scenarios():
    flagged = {
        scenario_id
        for scenario_id, scenario in SCENARIOS.items()
        if check(scenario.expected_action, MINIMAL_ARGS[scenario.expected_action],
                 scenario.transcript, scenario.account_context).flags
    }
    assert flagged == {"scenario_002", "scenario_008"}
