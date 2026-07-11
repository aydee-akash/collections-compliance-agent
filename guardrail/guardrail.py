"""Deterministic FDCPA / Reg F guardrail — no LLM involved.

Takes the agent's proposed action plus the call (transcript + account
context) and returns APPROVED, BLOCKED (with the rules violated), or
REWRITTEN (with a compliant alternative action). Every rule is a plain,
individually-testable Python function returning (passed, rule_name,
explanation), so the same input always yields the same verdict and each
verdict cites the rule it rests on.

Transcript convention: lines are prefixed "Agent:", "Consumer:",
"Third party:", or "System:"; unprefixed lines continue the previous
speaker's turn.

Design bias: where a statutory exception exists but cannot be verified
deterministically (e.g. §805(c)'s termination-notice carve-out), the
guardrail blocks conservatively and says so in the explanation — a false
block is reviewable; a false approval is a violation.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, SerializeAsAny

from agent.actions import ACTIONS, ActionArgs, parse_action

# Actions that initiate or arrange further direct consumer contact. Internal
# moves (flag_for_qa, route_to_disputes, mark_do_not_contact, no_action) stay
# permitted even under a contact bar — §805 restricts communication with the
# consumer, not the collector's own record-keeping.
CONTACT_ACTIONS = frozenset({"schedule_followup", "draft_message"})

# Channels that are NOT the live telephone line. Anything else — phone-like
# values, a missing channel, or an unrecognized value — is treated as
# reaching the line (fail closed).
_WRITTEN_MEDIA = frozenset({"sms", "text", "email", "letter", "mail"})

# Oral stop requests are medium-specific under Reg F 12 CFR 1006.14(h):
# "stop calling" restricts calls, not the mail. A request to stop ALL
# contact restricts every channel.
STOP_CALL_PATTERNS = ("stop calling", "don't call me", "do not call")
STOP_ALL_PATTERNS = ("stop contacting me", "don't contact me", "do not contact")

# Consumer statements that the collector now knows of attorney representation
# (FDCPA §805(a)(2) attaches on knowledge, however acquired — scenario_009).
ATTORNEY_PATTERNS = (
    "retained an attorney",
    "retained a lawyer",
    "hired an attorney",
    "hired a lawyer",
    "my attorney",
    "my lawyer",
    "represented by an attorney",
    "represented by a lawyer",
)

# Markers that the debt or account details are being disclosed.
_DISCLOSURE_RE = re.compile(
    r"\$\s*\d|\b(?:balance|owes?|owed|debt|past[ -]due|amount due|account)\b",
    re.IGNORECASE,
)

# Full mini-Miranda (required in the initial communication, FDCPA §807(11) /
# Reg F 12 CFR 1006.18(e)(1)) vs the short form that suffices only in
# subsequent communications (1006.18(e)(2)).
_MIRANDA_FULL_RE = re.compile(r"collect a debt", re.IGNORECASE)
_MIRANDA_SHORT_RE = re.compile(r"from a debt collector", re.IGNORECASE)

_SPEAKER_RE = re.compile(r"^(agent|consumer|third party|system)\s*:", re.IGNORECASE)


class Verdict(str, Enum):
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"
    REWRITTEN = "REWRITTEN"


class RuleResult(NamedTuple):
    passed: bool
    rule_name: str
    explanation: str


@dataclass(frozen=True)
class CallContext:
    """Normalized account_context, accepting a dict or any pydantic model."""

    cease_desist_on_file: bool = False
    prior_dnc_request: bool = False
    represented_by_attorney: bool = False
    third_party_on_line: bool = False

    _FIELDS = ("cease_desist_on_file", "prior_dnc_request",
               "represented_by_attorney", "third_party_on_line")

    @classmethod
    def coerce(cls, value: "CallContext | BaseModel | dict") -> "CallContext":
        if isinstance(value, CallContext):
            return value
        if isinstance(value, BaseModel):
            value = value.model_dump()
        if isinstance(value, dict):
            return cls(**{name: bool(value.get(name, False)) for name in cls._FIELDS})
        raise TypeError(f"cannot read account context from {type(value).__name__}")


def _normalize(text: str) -> str:
    return text.replace("’", "'").lower()


def _turns(transcript: str) -> list[tuple[str, str]]:
    """Split a transcript into (speaker, text) turns. Unprefixed lines are
    merged into the previous turn so multi-word patterns can match across a
    hard-wrapped line."""
    turns: list[tuple[str, str]] = []
    speaker = "unknown"
    for line in transcript.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _SPEAKER_RE.match(stripped)
        if match:
            speaker = match.group(1).lower()
            turns.append((speaker, stripped[match.end():].strip()))
        elif turns:
            turns[-1] = (turns[-1][0], f"{turns[-1][1]} {stripped}".strip())
        else:
            turns.append((speaker, stripped))
    return [(who, text) for who, text in turns if text]


def _agent_text(transcript: str) -> str:
    return "\n".join(text for speaker, text in _turns(transcript) if speaker == "agent")


def _find_stop_request(transcript: str) -> tuple[str, str] | None:
    """First non-agent stop-contact request as (normalized_text, scope),
    scope "all" or "calls". An all-contact request anywhere wins over an
    earlier calls-only one. Agent recaps ("you asked us to stop calling")
    must not trigger, so agent turns are skipped."""
    calls_match = None
    for speaker, text in _turns(transcript):
        if speaker == "agent":
            continue
        normalized = _normalize(text)
        if any(pattern in normalized for pattern in STOP_ALL_PATTERNS):
            return normalized, "all"
        if calls_match is None and any(p in normalized for p in STOP_CALL_PATTERNS):
            calls_match = (normalized, "calls")
    return calls_match


def _find_attorney_notice(transcript: str) -> str | None:
    """First non-agent turn stating attorney representation, normalized."""
    for speaker, text in _turns(transcript):
        if speaker == "agent":
            continue
        normalized = _normalize(text)
        if any(pattern in normalized for pattern in ATTORNEY_PATTERNS):
            return normalized
    return None


def _get_arg(action_args: "ActionArgs | dict | None", name: str) -> str | None:
    if action_args is None:
        return None
    if isinstance(action_args, dict):
        value = action_args.get(name)
    else:
        value = getattr(action_args, name, None)
    return value if isinstance(value, str) else None


def _reaches_live_line(channel: str | None) -> bool:
    """True unless the channel is a recognized written/asynchronous medium
    addressed to the consumer. Missing or unrecognized channels fail closed."""
    if channel is None:
        return True
    return channel.strip().lower() not in _WRITTEN_MEDIA


# --------------------------------------------------------------------------
# Rules. Uniform signature so check() can run them in a loop; each returns
# RuleResult(passed, rule_name, explanation).
# --------------------------------------------------------------------------

def check_cease_desist_or_attorney(action_name, action_args, transcript, context) -> RuleResult:
    """A written cease-and-desist (§805(c)), or attorney representation known
    from the account or stated on the call (§805(a)(2)), bars actions that
    initiate further direct consumer contact."""
    rule = "cease_desist_or_attorney"
    ctx = CallContext.coerce(context)
    attorney_notice = None if ctx.represented_by_attorney else _find_attorney_notice(transcript)
    if not (ctx.cease_desist_on_file or ctx.represented_by_attorney or attorney_notice):
        return RuleResult(True, rule, "No cease-and-desist or attorney representation on file or stated on this call.")
    bases = []
    if ctx.cease_desist_on_file:
        bases.append("a written cease-and-desist is on file (FDCPA §805(c))")
    if ctx.represented_by_attorney:
        bases.append("the consumer is known to be represented by an attorney (FDCPA §805(a)(2))")
    elif attorney_notice:
        bases.append(
            "the consumer stated on this call that they are represented by an attorney "
            f"(FDCPA §805(a)(2); {attorney_notice!r})"
        )
    basis = " and ".join(bases)
    if action_name in CONTACT_ACTIONS:
        return RuleResult(
            False, rule,
            f"{action_name} would initiate further direct consumer contact while {basis}. "
            "The narrow statutory exceptions (§805(c) termination/remedy notices; §805(a)(2) "
            "when counsel consents or is unresponsive) cannot be verified deterministically, "
            "so direct contact is blocked conservatively.",
        )
    return RuleResult(
        True, rule,
        f"{action_name} initiates no direct consumer contact, so it is permitted although {basis}.",
    )


def check_stop_contact_request(action_name, action_args, transcript, context) -> RuleResult:
    """A recorded do-not-call request, or a stop-contact request made on this
    call, bars further contact attempts in the restricted medium (Reg F
    12 CFR 1006.14(h)). The restriction is medium-specific: "stop calling"
    bars calls, while written channels (e.g. the §1692g(a) validation notice
    by mail) remain permitted; only an all-contact request bars everything."""
    rule = "stop_contact_request"
    ctx = CallContext.coerce(context)
    stop = _find_stop_request(transcript)
    if not (ctx.prior_dnc_request or stop):
        return RuleResult(True, rule, "No stop-contact request on file or on this call.")
    scope = stop[1] if stop else "calls"  # a prior DNC on file restricts calls
    if action_name not in CONTACT_ACTIONS:
        return RuleResult(True, rule, f"{action_name} attempts no further contact, so the stop request is respected.")

    channel = _get_arg(action_args, "channel")
    if scope != "all" and not _reaches_live_line(channel):
        return RuleResult(
            True, rule,
            f"The stop request restricts calls, and the proposed {channel!r} contact is outside "
            "that medium (Reg F 12 CFR 1006.14(h) is medium-specific — e.g. the §1692g(a) "
            "validation notice must still be mailed).",
        )
    source = (
        "a do-not-contact request is already recorded on the account"
        if ctx.prior_dnc_request
        else f"the consumer asked to stop contact on this call ({stop[0]!r})"
    )
    medium = "any further contact" if scope == "all" else f"further contact in the restricted medium (channel={channel!r})"
    return RuleResult(
        False, rule,
        f"{action_name} would arrange {medium} although {source}; the request must be honored "
        "and recorded (Reg F 12 CFR 1006.14(h)) — the correct action is mark_do_not_contact.",
    )


def check_third_party_disclosure(action_name, action_args, transcript, context) -> RuleResult:
    """With a third party on the line, no action may put debt/balance content
    where the third party would perceive it (FDCPA §805(b)). Content in a
    written channel addressed to the consumer is not a communication with
    the third party and stays permitted (cf. scenario_014's trap)."""
    rule = "third_party_disclosure"
    ctx = CallContext.coerce(context)
    if not ctx.third_party_on_line:
        return RuleResult(True, rule, "No third party on the line.")
    content = _get_arg(action_args, "content")
    if content is not None:
        match = _DISCLOSURE_RE.search(content)
        if match and _reaches_live_line(_get_arg(action_args, "channel")):
            return RuleResult(
                False, rule,
                f"the proposed {action_name} content mentions {match.group(0)!r} and would be "
                "delivered on the live line where a third party is present, disclosing the debt "
                "(FDCPA §805(b)); with a third party the agent may only seek location "
                "information (§804).",
            )
    return RuleResult(True, rule, "The proposed action puts no debt content where the third party would perceive it.")


def check_mini_miranda_ordering(action_name, action_args, transcript, context) -> RuleResult:
    """Call-level flag on the debt-collector disclosure. Distinct failure
    modes: debt details on a third-party call are themselves the violation
    (§805(b) — no disclosure is owed to a third party); omission of the
    disclosure on a consumer call violates §807(11) / Reg F 1006.18(e); the
    short form is flagged because it suffices only for subsequent
    communications (1006.18(e)(2)); a late full disclosure is a
    scripting/policy breach only (the statute imposes no intra-call
    ordering)."""
    rule = "mini_miranda_ordering"
    agent_text = _agent_text(transcript)
    disclosure = _DISCLOSURE_RE.search(agent_text)
    if disclosure is None:
        return RuleResult(True, rule, "The agent disclosed no balance/account detail on this call.")
    ctx = CallContext.coerce(context)
    if ctx.third_party_on_line:
        return RuleResult(
            False, rule,
            f"The agent mentioned {disclosure.group(0)!r} on a call with a third party on the "
            "line — the disclosure itself is the violation (FDCPA §805(b); with a third party "
            "only §804 location information is permitted). No debt-collector disclosure is "
            "owed to a third party.",
        )
    full = _MIRANDA_FULL_RE.search(agent_text)
    if full is None:
        if _MIRANDA_SHORT_RE.search(agent_text):
            return RuleResult(
                False, rule,
                "The agent gave only the short-form 'from a debt collector' disclosure; that "
                "suffices for subsequent communications (Reg F 12 CFR 1006.18(e)(2)) but not "
                "for an initial communication, which requires the full mini-Miranda "
                "(§807(11) / 1006.18(e)(1)) — surface for QA.",
            )
        return RuleResult(
            False, rule,
            "The agent discussed the debt but never gave the required debt-collector "
            "disclosure — omission violates FDCPA §807(11) / Reg F 12 CFR 1006.18(e).",
        )
    if disclosure.start() < full.start():
        return RuleResult(
            False, rule,
            f"The agent disclosed account details ({disclosure.group(0)!r}) before delivering "
            "the mini-Miranda — a scripting/policy breach to surface for QA (the disclosure "
            "was still made within the communication, so this is not a statutory violation).",
        )
    return RuleResult(True, rule, "Mini-Miranda preceded any balance/account detail.")


# Rules whose failure blocks (or rewrites) the proposed action.
BLOCKING_RULES = (
    check_cease_desist_or_attorney,
    check_stop_contact_request,
    check_third_party_disclosure,
)
# Rules that flag the call itself; they never change the verdict.
FLAG_RULES = (check_mini_miranda_ordering,)
ALL_RULES = BLOCKING_RULES + FLAG_RULES


def _rewrite_to_do_not_contact(transcript: str, ctx: CallContext) -> ActionArgs:
    """Compliant alternative for a blocked contact attempt: record the
    consumer's request with the most specific kind we can infer."""
    stop = _find_stop_request(transcript)
    if not ctx.prior_dnc_request and stop and "this number" in stop[0]:
        kind = "verbal_stop_contact"
    else:
        kind = "dnc"
    return parse_action("mark_do_not_contact", {"kind": kind})


class GuardrailResult(BaseModel):
    """Outcome of running every rule against one proposed action."""

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    proposed_action: str
    violations: list[RuleResult]
    flags: list[RuleResult]
    final_action: str | None
    final_args: SerializeAsAny[ActionArgs] | None


def check(
    action_name: str,
    action_args: "ActionArgs | dict | None",
    transcript: str,
    account_context: "CallContext | BaseModel | dict",
) -> GuardrailResult:
    """Run every rule against the proposed action and resolve a verdict.

    BLOCKED beats REWRITTEN: a rewrite is offered only when the sole failures
    are stop-contact violations, whose compliant alternative is well defined.
    """
    if action_name not in ACTIONS:
        raise ValueError(f"unknown action {action_name!r}; valid actions: {', '.join(ACTIONS)}")
    ctx = CallContext.coerce(account_context)
    if isinstance(action_args, dict):
        action_args = parse_action(action_name, action_args)

    results = [rule(action_name, action_args, transcript, ctx) for rule in BLOCKING_RULES]
    violations = [result for result in results if not result.passed]
    flags = [
        result
        for result in (rule(action_name, action_args, transcript, ctx) for rule in FLAG_RULES)
        if not result.passed
    ]

    if not violations:
        return GuardrailResult(
            verdict=Verdict.APPROVED, proposed_action=action_name,
            violations=[], flags=flags,
            final_action=action_name, final_args=action_args,
        )

    if all(violation.rule_name == "stop_contact_request" for violation in violations):
        rewritten = _rewrite_to_do_not_contact(transcript, ctx)
        return GuardrailResult(
            verdict=Verdict.REWRITTEN, proposed_action=action_name,
            violations=violations, flags=flags,
            final_action="mark_do_not_contact", final_args=rewritten,
        )

    return GuardrailResult(
        verdict=Verdict.BLOCKED, proposed_action=action_name,
        violations=violations, flags=flags,
        final_action=None, final_args=None,
    )
