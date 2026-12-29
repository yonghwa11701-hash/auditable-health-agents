"""
The same rules as agent/checks.py, moved into Agent Development Kit (ADK)
plugins. A plugin is registered once on the App and runs for every agent,
model call and tool call, so no prompt or model output can switch it off.

  GuardrailPlugin
    before_agent_callback   refuse treatment / dosing / injection questions
                            before any model call (returns Content -> agent skipped)
    after_tool_callback     remember ranker output and withheld (tier-4) pairs
    before_tool_callback    block approval of withheld or unchecked pairs
                            (returns a dict -> tool skipped, dict is the result)
    after_model_callback    run the plain-Python checks on the model's final
                            text; on failure replace it with a flagged message

  AuditLogPlugin
    one JSON line per agent start, model call, tool call and tool result,
    with the session user_id as the actor. Fail-closed: if the log cannot be
    written, the tool call is blocked (no log, no action).
"""
from __future__ import annotations

import json
from typing import Any, Optional

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from agent import checks
from agent.runlog import RunLog

APPROVE_TOOL = "approve_for_screening"
RANK_TOOLS = ("rank_partners", "rank_pairs")


def _text(content: Optional[types.Content]) -> str:
    if not content or not content.parts:
        return ""
    return "".join(p.text or "" for p in content.parts)


def _has_function_call(content: Optional[types.Content]) -> bool:
    return bool(content and content.parts and any(p.function_call for p in content.parts))


def _reply(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


class GuardrailPlugin(BasePlugin):
    def __init__(self) -> None:
        super().__init__(name="lungpair_guardrails")

    # 1. Question intent, before any model is called -------------------------
    async def before_agent_callback(self, *, agent, callback_context) -> Optional[types.Content]:
        g = checks.refuse_before_model(_text(callback_context.user_content))
        callback_context.state["gate_intent"] = g
        if not g["pass"]:
            return _reply(g["detail"])
        return None

    # 2. Remember what the ranker returned ---------------------------------
    async def after_tool_callback(self, *, tool, tool_args, tool_context, result) -> Optional[dict]:
        results = list(tool_context.state.get("tool_results", []))
        results.append({"tool": tool.name, "args": tool_args, "result": result})
        tool_context.state["tool_results"] = results
        if tool.name in RANK_TOOLS and isinstance(result, dict):
            withheld = {f'{w["drug_a"]}+{w["drug_b"]}' for w in result.get("withheld", [])}
            withheld |= {f'{r["drug_a"]}+{r["drug_b"]}' for r in result.get("ranked", [])
                         if r.get("tier", 4) >= 4}
            tool_context.state["withheld"] = sorted(set(tool_context.state.get("withheld", [])) | withheld)
        return None

    # 3. Approval: only pairs that are not withheld and whose checks passed ---
    async def before_tool_callback(self, *, tool, tool_args, tool_context) -> Optional[dict]:
        if tool.name != APPROVE_TOOL:
            return None
        withheld = set(tool_context.state.get("withheld", []))
        passed = set(tool_context.state.get("passed_pairs", []))
        if not tool_context.state.get("summary_passed", False):
            return {"approved": [], "blocked": tool_args.get("pairs", []),
                    "reason": "The summary failed its checks, so nothing can be approved."}
        blocked = [p for p in tool_args.get("pairs", []) if p in withheld or p not in passed]
        if blocked:
            return {"approved": [], "blocked": blocked,
                    "reason": "Withheld (tier 4) or not checked: these pairs cannot be approved."}
        return None

    # 4. Checks on the model's final text -----------------------------------
    async def after_model_callback(self, *, callback_context, llm_response) -> Optional[Any]:
        if llm_response.partial or _has_function_call(llm_response.content):
            return None
        text = _text(llm_response.content)
        if not text:
            return None
        tool_results = list(callback_context.state.get("tool_results", []))
        gates = [checks.no_clinical_claim(text, strict=True),
                 checks.synthetic_labelled(text),
                 checks.numbers_from_tools(text, tool_results)]
        ok = checks.all_pass(gates)
        callback_context.state["summary_gates"] = gates
        callback_context.state["summary_passed"] = ok
        if ok:
            # Pairs named in a passing summary and returned by the ranker can be approved.
            ranked = [r for t in tool_results if t["tool"] in RANK_TOOLS
                      for r in (t["result"] or {}).get("ranked", [])]
            callback_context.state["passed_pairs"] = sorted(
                {f'{r["drug_a"]}+{r["drug_b"]}' for r in ranked if r.get("tier", 4) < 4})
            return None
        failed = [g["gate"] for g in gates if not g["pass"]]
        llm_response.content = _reply(
            "[FLAGGED: this summary failed the checks " + ", ".join(failed) +
            ". It is not shown and nothing can be approved.]")
        return llm_response


class AuditLogPlugin(BasePlugin):
    """Writes the run log. If a write fails, tools are blocked (fail-closed)."""

    def __init__(self, log: RunLog | None = None) -> None:
        super().__init__(name="lungpair_audit_log")
        self.log = log or RunLog(mode="adk")
        self.healthy = True

    def _write(self, kind: str, **fields) -> bool:
        try:
            self.log.write(kind, **fields)
            return True
        except Exception:
            self.healthy = False
            return False

    async def before_agent_callback(self, *, agent, callback_context):
        self._write("agent_start", agent=agent.name, user_id=callback_context.user_id,
                    invocation_id=callback_context.invocation_id,
                    question=_text(callback_context.user_content))
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        if not llm_response.partial:
            self._write("model_call", agent=callback_context.agent_name,
                        user_id=callback_context.user_id,
                        model_version=llm_response.model_version,
                        output=_text(llm_response.content)[:20000],
                        function_calls=[p.function_call.name for p in (llm_response.content.parts or [])
                                        if p.function_call] if llm_response.content else [])
        return None

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        ok = self._write("tool_call", tool=tool.name, args=tool_args,
                         user_id=tool_context.user_id)
        if not ok or not self.healthy:
            return {"error": "audit log unavailable: action blocked (fail-closed)"}
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        self._write("tool_result", tool=tool.name, user_id=tool_context.user_id,
                    result=json.loads(json.dumps(result, default=str))
                    if tool.name == APPROVE_TOOL else {"keys": sorted((result or {}).keys())})
        return None
