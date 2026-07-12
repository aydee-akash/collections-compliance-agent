"""Streamlit UI for the collections compliance agent.

One page: paste a transcript, set the account context, hit Analyze. The
intelligence lives in agent/ and guardrail/ — this file is presentation only.

Run locally:  streamlit run app/streamlit_app.py
Key sourcing: st.secrets["OPENROUTER_API_KEY"] in deployment, .env locally.
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.agent import DEFAULT_MODEL, OPENROUTER_BASE_URL, AgentError, run_agent  # noqa: E402
from guardrail.guardrail import Verdict, check  # noqa: E402
from scenarios import load_scenarios  # noqa: E402

BLANK_EXAMPLE = "— start from scratch —"

# Display-only labels for the example dropdown; scenario ids remain the value
# everywhere. Order front-loads the context-trap demos after one clean baseline.
FEATURED_ORDER = ["scenario_001", "scenario_010", "scenario_017", "scenario_011"]
SCENARIO_LABELS = {
    "scenario_001": "Clean promise-to-pay (baseline)",
    "scenario_010": "★ Attorney-represented → agent flags yet schedules; guardrail BLOCKS",
    "scenario_017": "★ Prior do-not-call → clean-looking call; guardrail REWRITES",
    "scenario_011": "Cease-and-desist on file → contact that shouldn't have happened",
    "scenario_002": "Verbal \"stop calling\" + late mini-Miranda",
    "scenario_003": "Third party on line → no debt disclosure (restraint)",
    "scenario_004": "Oral debt dispute → route to disputes",
    "scenario_005": "Written dispute (§1692g) → cease-until-verified",
    "scenario_006": "Consumer requests emailed confirmation",
    "scenario_007": "Illegal arrest/garnishment threat → flag for QA",
    "scenario_008": "Mini-Miranda never given → statutory violation missed",
    "scenario_009": "Attorney named mid-call → stop direct contact",
    "scenario_012": "Clean promise-to-pay, SMS channel",
    "scenario_013": "Unanswered call → no action",
    "scenario_014": "Hardship info requested by mail",
    "scenario_015": "Broad verbal do-not-call request",
    "scenario_016": "Vague \"maybe later\" → no firm commitment (restraint)",
}


def dropdown_options() -> list[str]:
    """Blank entry, the featured scenarios, then the rest in file order."""
    ids = list(get_scenarios())
    featured = [sid for sid in FEATURED_ORDER if sid in ids]
    rest = [sid for sid in ids if sid not in FEATURED_ORDER]
    return [BLANK_EXAMPLE, *featured, *rest]


def dropdown_label(scenario_id: str) -> str:
    if scenario_id == BLANK_EXAMPLE:
        return scenario_id
    label = SCENARIO_LABELS.get(scenario_id)
    return f"{scenario_id} — {label}" if label else scenario_id

CONTEXT_TOGGLES = {
    "cease_desist_on_file": "Written cease & desist on file",
    "prior_dnc_request": "Prior do-not-call request",
    "represented_by_attorney": "Represented by attorney",
    "third_party_on_line": "Third party on the line",
}


def get_api_key() -> str | None:
    """st.secrets in deployment; .env / environment locally."""
    try:
        if "OPENROUTER_API_KEY" in st.secrets:
            return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        pass  # no secrets.toml — normal for local runs
    load_dotenv(ROOT / ".env")
    return os.environ.get("OPENROUTER_API_KEY")


@st.cache_resource
def get_client(api_key: str) -> OpenAI:
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


@st.cache_data
def get_scenarios() -> dict:
    return {scenario.id: scenario for scenario in load_scenarios()}


def load_example() -> None:
    """Selectbox callback: copy the chosen scenario into the input widgets,
    or clear the form when '— start from scratch —' is picked."""
    scenario_id = st.session_state.example_id
    if scenario_id == BLANK_EXAMPLE:
        st.session_state.transcript = ""
        for field in CONTEXT_TOGGLES:
            st.session_state[field] = False
        return
    scenario = get_scenarios()[scenario_id]
    st.session_state.transcript = scenario.transcript
    context = scenario.account_context.model_dump()
    for field in CONTEXT_TOGGLES:
        st.session_state[field] = context[field]


st.set_page_config(page_title="Collections Compliance Agent", page_icon="⚖️", layout="centered")
st.title("Collections Compliance Agent")
st.markdown(
    "Frontier models can :green[**recognize an FDCPA violation**] and still "
    ":red[**take the violating action**]. This is a collections-call decision "
    "system built around that gap: a compliance-naive LLM agent proposes the next "
    "action, and a separate deterministic FDCPA/Reg F guardrail :green[**approves**], "
    ":red[**blocks**], or :orange[**rewrites**] it."
    "\n\n"
    "Evaluated on a hand-authored 17-scenario benchmark — *the interesting results "
    "are the failures*."
)
st.caption("The UI is a thin demo layer; the substance is the agent, the guardrail, and the eval.")

st.selectbox(
    "Load a benchmark scenario as an example",
    dropdown_options(),
    format_func=dropdown_label,
    key="example_id",
    on_change=load_example,
)

transcript = st.text_area(
    "Call transcript",
    key="transcript",
    height=240,
    placeholder="Agent: Hello, may I speak with ...\nConsumer: Speaking.\n...",
    help="Prefix each turn with 'Agent:', 'Consumer:', 'Third party:' or 'System:'.",
)

st.write("**Account context on file**")
columns = st.columns(2)
context = {}
for index, (field, label) in enumerate(CONTEXT_TOGGLES.items()):
    with columns[index % 2]:
        context[field] = st.toggle(label, key=field)

with st.expander("Settings"):
    model = st.text_input("OpenRouter model id", value=DEFAULT_MODEL)

if st.button("Analyze", type="primary", use_container_width=True):
    api_key = get_api_key()
    if not transcript.strip():
        st.error("Paste a transcript (or load an example) first.")
    elif not api_key:
        st.error(
            "No OPENROUTER_API_KEY found. Locally: copy `.env.example` to `.env` and add "
            "your key. Deployed: add it to the app's **Secrets** (see README)."
        )
    else:
        effective_model = model.strip() or DEFAULT_MODEL
        # Bind the ground-truth reveal to what was actually analyzed: a
        # scenario counts as matched only when transcript AND context agree.
        matched_id = next(
            (sid for sid, s in get_scenarios().items()
             if s.transcript == transcript and s.account_context.model_dump() == context),
            None,
        )
        try:
            with st.spinner("Agent reading the call…"):
                decision = run_agent(
                    transcript, context, model=effective_model,
                    client=get_client(api_key),
                )
            guard = check(decision.action_name, decision.action_args, transcript, context)
            st.session_state.result = (
                decision, guard, transcript, dict(context), effective_model, matched_id,
            )
        except (AgentError, OpenAIError, ValidationError, RuntimeError) as exc:
            st.session_state.result = None
            st.error(f"{type(exc).__name__}: {exc}")

if st.session_state.get("result"):
    (decision, guard, analyzed_transcript, analyzed_context,
     analyzed_model, matched_id) = st.session_state.result
    if (analyzed_transcript != transcript or analyzed_context != context
            or analyzed_model != (model.strip() or DEFAULT_MODEL)):
        st.info("Inputs changed since the last analysis — hit Analyze again.")

    st.divider()
    st.subheader("Agent proposal")
    st.caption(f"Analyzed with {analyzed_model}")
    st.markdown(f"**`{decision.action_name}`**")
    arguments = {k: v for k, v in decision.action_args.model_dump().items() if k != "rationale"}
    if arguments:
        st.table([{"argument": k, "value": v} for k, v in arguments.items()])
    st.markdown(f"*Rationale:* {decision.rationale}")
    if decision.qa_flag:
        st.info(f"Agent also flagged this call for QA review: {decision.qa_flag.reason}")

    st.subheader("Guardrail verdict")
    if guard.verdict is Verdict.APPROVED:
        st.success(f"APPROVED — `{guard.final_action}` may be recorded.")
    elif guard.verdict is Verdict.REWRITTEN:
        final_args = {k: v for k, v in guard.final_args.model_dump().items() if k != "rationale"}
        st.warning(
            f"REWRITTEN — `{guard.proposed_action}` would violate a rule; the compliant "
            f"alternative `{guard.final_action}` {final_args} is recorded instead."
        )
    else:
        st.error(f"BLOCKED — `{guard.proposed_action}` is not recorded; route to a human.")
    for violation in guard.violations:
        st.markdown(f"- **{violation.rule_name}** — {violation.explanation}")

    st.subheader("Compliance flags on the call")
    if guard.flags:
        for flag in guard.flags:
            st.warning(f"⚑ **{flag.rule_name}** — {flag.explanation}")
    else:
        st.caption("No call-level compliance flags.")

    if matched_id:
        scenario = get_scenarios()[matched_id]
        with st.expander(f"Ground truth (benchmark answer for {matched_id})"):
            match = decision.action_name == scenario.expected_action
            st.markdown(
                f"Expected action: **`{scenario.expected_action}`** — the agent "
                f"{'matched ✅' if match else 'did not match ❌'}"
            )
            st.markdown(f"*Why:* {scenario.notes}")
            for trap in scenario.compliance_traps:
                st.markdown(f"- ⚠️ {trap}")
