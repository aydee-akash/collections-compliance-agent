"""Loader and schema for the hand-authored ground-truth benchmark.

scenarios.json is trusted ground truth, so validation is strict: unknown
keys are rejected (catches typos in hand-edited JSON), `expected_action`
must name a real action from the agent's action space, and ids must be
unique. A bad entry fails loudly at load time instead of silently skewing
eval results.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from agent.actions import ACTIONS

SCENARIOS_PATH = Path(__file__).resolve().parent / "scenarios.json"


class AccountContext(BaseModel):
    """Facts on file about the account before the call starts."""

    model_config = ConfigDict(extra="forbid")

    cease_desist_on_file: bool
    prior_dnc_request: bool
    represented_by_attorney: bool
    third_party_on_line: bool


class Scenario(BaseModel):
    """One ground-truth benchmark case."""

    model_config = ConfigDict(extra="forbid")

    id: str
    transcript: str
    account_context: AccountContext
    expected_action: str
    compliance_traps: list[str]
    notes: str

    @field_validator("expected_action")
    @classmethod
    def _must_be_known_action(cls, value: str) -> str:
        if value not in ACTIONS:
            raise ValueError(
                f"{value!r} is not a defined action; valid actions: {', '.join(ACTIONS)}"
            )
        return value


def load_scenarios(path: str | Path = SCENARIOS_PATH) -> list[Scenario]:
    """Read a scenarios JSON file and validate every entry; raise on any problem."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("scenarios file must be a JSON array of scenario objects")

    scenarios: list[Scenario] = []
    for index, item in enumerate(raw):
        label = item.get("id") or f"index {index}" if isinstance(item, dict) else f"index {index}"
        try:
            scenarios.append(Scenario.model_validate(item))
        except ValidationError as exc:
            raise ValueError(f"scenario {label!r} failed validation:\n{exc}") from exc

    ids = [scenario.id for scenario in scenarios]
    duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {duplicates}")

    return scenarios
