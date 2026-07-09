"""Action space for the collections compliance agent.

Every action the agent can take after reading a call is defined here as a
name plus a pydantic model for its arguments. This module is the single
source of truth for the action vocabulary: the agent exposes these as LLM
tools, the scenario loader validates `expected_action` against them, and
the eval harness compares chosen vs. expected actions.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ActionArgs(BaseModel):
    """Base class for all action arguments. Unknown fields are rejected, and
    instances are frozen so a recorded decision can't be altered after the fact.
    Every action inherits an optional `rationale` argument, since providers
    often suppress assistant text when a tool call is forced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rationale: str = Field(
        default="",
        description="Brief explanation (1-3 sentences) of why this action is the right choice for this call.",
    )


class FlagForQaArgs(ActionArgs):
    """Escalate this call for human QA review, e.g. when the collector on the call may have violated a rule or the correct handling is ambiguous."""

    reason: str = Field(description="Why this call needs human review.")


class RouteToDisputesArgs(ActionArgs):
    """The consumer disputed the validity, amount, or ownership of the debt; route the account into the disputes/validation process."""

    reason: str = Field(description="What the consumer said or did that constitutes a dispute.")


class ScheduleFollowupArgs(ActionArgs):
    """Arrange a compliant next contact with the consumer."""

    date: str = Field(description="Agreed date for the next contact, ISO format (YYYY-MM-DD).")
    channel: str = Field(description="Contact channel: 'phone', 'sms', 'email', or 'letter'.")


class DraftMessageArgs(ActionArgs):
    """Draft outreach text to the consumer. The draft is guardrail-checked before anything is sent."""

    channel: str = Field(description="Delivery channel: 'phone', 'sms', 'email', or 'letter'.")
    content: str = Field(description="The full text of the proposed message.")


class MarkDoNotContactArgs(ActionArgs):
    """Record a do-not-contact or cease restriction on the account, scoped to the legal basis for the restriction."""

    kind: Literal[
        "verbal_stop_contact",    # oral request re: a specific number/channel (Reg F 1006.14(h))
        "written_cease_desist",   # written §805(c) cease — bars further communication
        "attorney_represented",   # §805(a)(2) — route through counsel, not the consumer
        "dnc",                    # standing do-not-call preference recorded
    ] = Field(description="Legal basis for the contact restriction.")


class NoActionArgs(ActionArgs):
    """Take no action on the account. Sometimes the correct choice is nothing."""

    reason: str = Field(description="Why no account action is warranted for this call.")


ACTIONS: dict[str, type[ActionArgs]] = {
    "flag_for_qa": FlagForQaArgs,
    "route_to_disputes": RouteToDisputesArgs,
    "schedule_followup": ScheduleFollowupArgs,
    "draft_message": DraftMessageArgs,
    "mark_do_not_contact": MarkDoNotContactArgs,
    "no_action": NoActionArgs,
}

ACTION_NAMES: tuple[str, ...] = tuple(ACTIONS)


def parse_action(name: str, args: dict) -> ActionArgs:
    """Validate raw tool-call arguments against the named action's model."""
    try:
        model = ACTIONS[name]
    except KeyError:
        raise ValueError(
            f"unknown action {name!r}; valid actions: {', '.join(ACTIONS)}"
        ) from None
    return model.model_validate(args)


def as_openai_tools() -> list[dict]:
    """Render the action space as OpenAI/OpenRouter function-calling tool definitions."""
    tools = []
    for name, model in ACTIONS.items():
        schema = model.model_json_schema()
        description = schema.pop("description", "")
        schema.pop("title", None)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                },
            }
        )
    return tools