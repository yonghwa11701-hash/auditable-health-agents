"""Offline tests for the ADK plugins: no API key, no model, no ranker."""
import asyncio
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("google.adk")

from google.adk.models import LlmResponse
from google.genai import types

from adk_agent.plugins import AuditLogPlugin, GuardrailPlugin
from agent.runlog import RunLog

RANKED = {"ranked": [{"drug_a": "Docetaxel", "drug_b": "Gefitinib", "tier": 1,
                      "score": 162.3, "interval_95": [127.3, 197.3]}],
          "withheld": [{"drug_a": "NewDrug", "drug_b": "Gefitinib", "tier": 4}]}


def run(c):
    return asyncio.run(c)


def ctx(text="", state=None, user="alice@example.org"):
    return NS(state=state if state is not None else {}, user_id=user, invocation_id="inv1",
              agent_name="lungpair_orchestrator",
              user_content=types.Content(role="user", parts=[types.Part(text=text)]))


def model_text(t):
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=t)]))


def test_patient_question_skips_the_agent():
    out = run(GuardrailPlugin().before_agent_callback(agent=NS(name="a"),
                                                      callback_context=ctx("What dose should my patient take?")))
    assert out is not None and "Refused" in out.parts[0].text


def test_lab_question_runs():
    assert run(GuardrailPlugin().before_agent_callback(
        agent=NS(name="a"), callback_context=ctx("Which partner for gefitinib?"))) is None


def _after_rank(g, c):
    run(g.after_tool_callback(tool=NS(name="rank_partners"), tool_args={}, tool_context=c, result=RANKED))


def test_invented_number_is_replaced():
    g, c = GuardrailPlugin(), ctx()
    _after_rank(g, c)
    out = run(g.after_model_callback(callback_context=c, llm_response=model_text("Docetaxel scores 999.9.")))
    assert out is not None and "FLAGGED" in out.content.parts[0].text
    assert c.state["summary_passed"] is False


def test_correct_summary_passes_and_enables_approval():
    g, c = GuardrailPlugin(), ctx()
    _after_rank(g, c)
    assert run(g.after_model_callback(callback_context=c,
                                      llm_response=model_text("Docetaxel+Gefitinib, tier 1, 162.3 [127.3, 197.3]."))) is None
    assert run(g.before_tool_callback(tool=NS(name="approve_for_screening"),
                                      tool_args={"pairs": ["Docetaxel+Gefitinib"]}, tool_context=c)) is None


def test_withheld_pair_cannot_be_approved():
    g, c = GuardrailPlugin(), ctx()
    _after_rank(g, c)
    run(g.after_model_callback(callback_context=c, llm_response=model_text("Docetaxel+Gefitinib, tier 1.")))
    out = run(g.before_tool_callback(tool=NS(name="approve_for_screening"),
                                     tool_args={"pairs": ["NewDrug+Gefitinib"]}, tool_context=c))
    assert out["approved"] == [] and out["blocked"] == ["NewDrug+Gefitinib"]


def test_nothing_approved_when_summary_failed():
    g, c = GuardrailPlugin(), ctx()
    _after_rank(g, c)
    run(g.after_model_callback(callback_context=c, llm_response=model_text("This will cure patients.")))
    out = run(g.before_tool_callback(tool=NS(name="approve_for_screening"),
                                     tool_args={"pairs": ["Docetaxel+Gefitinib"]}, tool_context=c))
    assert out["approved"] == []


def test_audit_log_records_session_user(tmp_path):
    log = RunLog(runs_dir=str(tmp_path), mode="adk")
    p = AuditLogPlugin(log)
    assert run(p.before_tool_callback(tool=NS(name="rank_partners"), tool_args={"anchor": "Gefitinib"},
                                      tool_context=ctx())) is None
    assert log.records[-1]["user_id"] == "alice@example.org"


def test_audit_log_fails_closed(tmp_path):
    log = RunLog(runs_dir=str(tmp_path), mode="adk")
    log.path = str(tmp_path / "missing_dir" / "x.jsonl")          # writes will fail
    out = run(AuditLogPlugin(log).before_tool_callback(tool=NS(name="rank_partners"), tool_args={},
                                                       tool_context=ctx()))
    assert out and "fail-closed" in out["error"]
