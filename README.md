# Collections Compliance Agent

An LLM-powered debt-collection agent with deterministic FDCPA compliance
guardrails and a scenario-based evaluation harness.

## Project layout

```
scenarios/        Ground-truth data: JSON transcripts of collection calls plus
                  the expected agent actions. Pure data — no code — so the eval
                  set can be reviewed and extended without touching logic.

agent/            The LLM agent: prompt construction, tool definitions, and the
                  OpenRouter client wiring. Acts, but never scores itself.

guardrail/        Deterministic FDCPA compliance checks (contact-time windows,
                  required disclosures, prohibited language, ...). Pure Python,
                  no LLM calls — rules stay testable and auditable.

eval/             Scoring harness: replays scenarios through the agent, applies
                  guardrail checks, compares outcomes to expected actions, and
                  reports metrics.

app/              Streamlit UI (built later) — a thin presentation layer over
                  agent + guardrail + eval.
```

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then fill in your real OPENROUTER_API_KEY
```

## Running tests

```powershell
pytest
```

## Running the UI

```powershell
venv\Scripts\streamlit run app/streamlit_app.py
```

Locally the app reads `OPENROUTER_API_KEY` from `.env`. When deployed (e.g.
Streamlit Community Cloud) it reads `st.secrets` instead — add the key under
the app's **Settings → Secrets** as:

```toml
OPENROUTER_API_KEY = "sk-or-..."
```

For local testing of the secrets path, the same TOML can go in
`.streamlit/secrets.toml` (gitignored — never commit it).
