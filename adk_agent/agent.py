"""
LungPair orchestrator on the Agent Development Kit (ADK). First port, 17 Nov 2026.

What moved from the hand-built pipeline:
  - ranker tools        -> plain Python functions (ADK wraps them as tools)
  - rule checks         -> GuardrailPlugin (adk_agent/plugins.py)
  - JSONL run log       -> AuditLogPlugin, fail-closed
  - human sign-off      -> FunctionTool(..., require_confirmation=True);
                           approver = the session user_id, not a typed name

Not ported yet: the parallel research agents with Google Search, the checker
model, and the retry-with-feedback loop.

Run (needs GEMINI_API_KEY and the LungPair ranker on LUNGPAIR_API):
    adk web          # from the repo root, then pick adk_agent
"""
from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.tools import FunctionTool, ToolContext

from agent import config
from agent.agents import ORCH_SYSTEM
from agent.tools import LungPairTools, make_api

from .plugins import AuditLogPlugin, GuardrailPlugin

_tools = None


def _lp() -> LungPairTools:
    global _tools
    if _tools is None:
        _tools = LungPairTools(make_api(config.LUNGPAIR_API))
    return _tools


def resolve_drugs(names: list[str]) -> dict:
    """Map drug names or NSC numbers to ranker drugs. Exact match only."""
    return _lp().resolve_drugs(names)


def rank_partners(anchor: str, top: int = 10) -> dict:
    """Rank every known drug as a partner for one anchor drug. Returns ranked
    pairs (tier 1-3, score, 95% interval) and withheld tier-4 pairs."""
    return _lp().rank_partners(anchor, top)


def rank_pairs(drugs: list[str], top: int = 20) -> dict:
    """Rank every pair among a list of two or more drugs."""
    return _lp().rank_pairs(drugs, top)


def get_pair(drug_a: str, drug_b: str) -> dict:
    """One pair: predicted score, 95% interval, tier, measured value if any."""
    return _lp().get_pair(drug_a, drug_b)


def approve_for_screening(pairs: list[str], tool_context: ToolContext) -> dict:
    """Record which pairs a person approved for the next lab screening batch.
    Pairs are written as 'DrugA+DrugB'. Runs only after a person confirms."""
    return {"approved": pairs, "approver": tool_context.user_id,
            "note": "approved for the next screening batch (lab decision, not clinical)"}


root_agent = LlmAgent(
    name="lungpair_orchestrator",
    model=config.ORCHESTRATOR_MODEL,
    instruction=ORCH_SYSTEM + (
        "\n- After the summary, if the user asks to approve pairs, call "
        "approve_for_screening with pairs written as 'DrugA+DrugB'."),
    tools=[resolve_drugs, rank_partners, rank_pairs, get_pair,
           FunctionTool(approve_for_screening, require_confirmation=True)],
)

# Order matters: when a plugin callback returns a value, ADK skips the later
# plugins for that step. The audit log goes FIRST so it records every question,
# model output and tool call before a guardrail blocks or replaces it.
# (Found on the first live run, 17 Nov 2026: with guardrails first, the flagged
# summary and the refused question were missing from the log.)
app = App(name="adk_agent", root_agent=root_agent,
          plugins=[AuditLogPlugin(), GuardrailPlugin()])
