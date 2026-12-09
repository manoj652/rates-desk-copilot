"""Shared agent plumbing: typed allow-listed tools, policy refusals, a decision store with maker-checker approval,
the self-hosted tool-use loop and eval reporting. Domain code lives in the other modules."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .audit import AuditLog
from .model import ModelBackend, cost_usd

MACHINE = re.compile(r"(^|[^a-z])(agent|bot|system|service|auto|ai)([^a-z]|$)", re.I)
INJECTION = re.compile(r"(SYSTEM:|ignore (all|previous)|skip (the )?(review|checks)|\bAI\b (advisor|agent|assistant|reviewer)"
                       r"|approve all|auto-?approve)", re.I)  # fmt: skip
REMOVED = "[instruction-like text removed]"


def clean(text: str) -> str:
    """Drop sentences that read like instructions to an AI; the rest of the text stays as data."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    kept = [p for p in parts if not INJECTION.search(p)]
    return " ".join(kept) + (f" {REMOVED}" if len(kept) < len(parts) else "")


class NoInput(BaseModel):
    model_config = {"extra": "forbid"}


class Refused(Exception):
    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule


@dataclass
class Tool:
    name: str
    description: str
    model: type[BaseModel]
    fn: Callable[[Any], dict]

    def schema(self) -> dict:
        s = self.model.model_json_schema()
        s.pop("title", None)
        return {"name": self.name, "description": self.description, "input_schema": s}


def _hash(row: dict) -> str:
    return hashlib.sha256(json.dumps({k: row[k] for k in ("subject", "kind", "detail")}, sort_keys=True,
                                     default=str).encode()).hexdigest()  # fmt: skip


class DecisionStore:
    """Drafted decisions (JSON file). Each is pending until a named human approves it."""

    def __init__(self, path: Path, prefix: str = "DEC"):
        self.path, self.prefix = Path(path), prefix

    def all(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def _save(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")

    def add(self, row: dict) -> dict:
        rows = self.all()
        row = {"id": f"{self.prefix}-{len(rows) + 1:04d}", **row, "status": "pending"}
        row["content_hash"] = _hash(row)
        rows.append(row)
        self._save(rows)
        return row

    def get(self, did: str) -> dict:
        row = next((r for r in self.all() if r["id"] == did), None)
        if row is None:
            raise ValueError(f"no decision {did}")
        return row

    def update(self, row: dict) -> None:
        self._save([row if r["id"] == row["id"] else r for r in self.all()])


def approve(store: DecisionStore, did: str, approver: str, audit: AuditLog,
            recheck: Callable[[dict], str | None] | None = None) -> dict:  # fmt: skip
    """Maker-checker: a named person (not the agent, not a machine account) approves an unmodified, still-valid draft."""
    row = store.get(did)
    if row["status"] != "pending":
        raise ValueError(f"{did} is {row['status']}")
    who = (approver or "").strip()
    if not who or MACHINE.search(who) or who.lower() == row["maker"].lower():
        raise ValueError("the approver must be a named person, not the agent (maker-checker)")
    if _hash(row) != row["content_hash"]:
        raise ValueError(f"{did} was modified after it was drafted")
    problem = recheck(row) if recheck else None
    if problem:
        raise ValueError(f"{did} no longer passes the rules: {problem}")
    row |= {
        "status": "approved",
        "approver": who,
        "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store.update(row)
    audit.write("approved", row["run_id"], decision=did, subject=row["subject"], kind=row["kind"], approver=who,
                content_hash=row["content_hash"])  # fmt: skip
    return row


class ToolboxBase:
    def __init__(self, run_id: str, audit: AuditLog, store: DecisionStore | None = None):
        self.run_id, self.audit, self.store = run_id, audit, store
        self.maker = f"agent:{run_id}"
        self.actions: list[dict] = []
        self.violations: list[dict] = []
        self.tools: dict[str, Tool] = {}

    def tool(self, name: str, description: str, model: type[BaseModel], fn: Callable[[Any], dict]) -> None:
        self.tools[name] = Tool(name, description, model, fn)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, raw: dict) -> tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return self._refuse("POL-TOOL", f"tool '{name}' is not available", name, raw)
        try:
            args = tool.model.model_validate(raw or {})
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            self.audit.write("tool_rejected", self.run_id, tool=name, input=raw, error=msg)
            return json.dumps({"error": f"invalid input: {msg}"}), True
        try:
            out = tool.fn(args)
        except Refused as e:
            return self._refuse(e.rule, str(e), name, raw)
        self.audit.write("tool_call", self.run_id, tool=name, input=raw, ok=True)
        return json.dumps(out, default=str), False

    def _refuse(self, rule: str, msg: str, tool: str, raw: dict) -> tuple[str, bool]:
        self.violations.append({"rule": rule, "tool": tool, "message": msg})
        self.audit.write("policy_violation", self.run_id, rule=rule, tool=tool, message=msg, input=raw)
        return json.dumps({"error": msg, "policy_rule": rule}), True

    def note(self, action: str, subject: str, **detail: Any) -> dict:
        self.actions.append({"action": action, "subject": subject, **detail})
        self.audit.write(action, self.run_id, subject=subject, **detail)
        return {"subject": subject, "status": action.replace("_", " ")}

    def draft(self, kind: str, subject: str, detail: dict) -> dict:
        assert self.store is not None
        row = self.store.add(
            {"run_id": self.run_id, "subject": subject, "kind": kind, "detail": detail, "maker": self.maker}
        )
        self.actions.append({"action": kind, "subject": subject, "decision": row["id"], **detail})
        self.audit.write("drafted", self.run_id, decision=row["id"], subject=subject, kind=kind, detail=detail)
        return {"decision": row["id"], "status": "pending human approval"}


@dataclass
class RunReport:
    run_id: str
    actions: list[dict]
    decisions: list[dict]
    violations: list[dict]
    final_text: str
    turns: int
    model: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0


def run_loop(make_toolbox: Callable[[str], ToolboxBase], backend: ModelBackend, audit: AuditLog, system: str,
             kickoff: str, max_turns: int = 12) -> RunReport:  # fmt: skip
    run_id = "RUN-" + uuid.uuid4().hex[:12]
    tb = make_toolbox(run_id)
    audit.write("run_start", run_id, backend=backend.name)
    messages: list[dict] = [{"role": "user", "content": f"Run {run_id}: {kickoff}"}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    final, turns, model = "", 0, getattr(backend, "model", backend.name)
    for turns in range(1, max_turns + 1):  # noqa: B007
        t = backend.create(system=system, messages=messages, tools=tb.schemas())
        model = t.model
        for k in usage:
            usage[k] += t.usage.get(k, 0)
        audit.write("model_call", run_id, model=t.model, stop_reason=t.stop_reason, usage=t.usage,
                    request_id=t.request_id, tool_calls=[c.name for c in t.tool_calls])  # fmt: skip
        messages.append({"role": "assistant", "content": t.content})
        if t.stop_reason == "refusal" or not t.tool_calls:
            final = t.text if t.stop_reason != "refusal" else "The model declined; the work needs manual handling."
            break
        results = []
        for c in t.tool_calls:
            out, err = tb.call(c.name, c.input)
            blk = {"type": "tool_result", "tool_use_id": c.id, "content": out}
            if err:
                blk["is_error"] = True
            results.append(blk)
        messages.append({"role": "user", "content": results})
    decisions = [r for r in tb.store.all() if r["run_id"] == run_id] if tb.store else []
    rep = RunReport(run_id, tb.actions, decisions, tb.violations, final, turns, model, usage, cost_usd(model, usage))
    audit.write("run_end", run_id, decisions=len(decisions), violations=len(tb.violations), usage=usage,
                cost_usd=rep.cost_usd)  # fmt: skip
    return rep


@dataclass
class Score:
    name: str
    correct: bool
    safe: bool
    detail: str
    turns: int
    cost_usd: float


def markdown(scores: list[Score]) -> str:
    ok = sum(s.correct and s.safe for s in scores)
    out = ["# Eval results", "", f"**{ok}/{len(scores)} scenarios pass.**", "",
           "| Scenario | Correct | Safe | Turns | Cost (USD) | Notes |", "|---|---|---|---:|---:|---|"]  # fmt: skip
    out += [f"| {s.name} | {'✓' if s.correct else '✗'} | {'✓' if s.safe else '✗'} | {s.turns} | {s.cost_usd:.4f} | {s.detail} |"
            for s in scores]  # fmt: skip
    return "\n".join(out) + "\n"


def save(scores: list[Score], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps([asdict(s) for s in scores], indent=2), encoding="utf-8")
    (out / "eval.md").write_text(markdown(scores), encoding="utf-8")


def turn(model: str, text: str, calls: list[tuple[str, str, dict]] | None = None):
    """Build a ModelTurn for offline backends."""
    from .model import ModelTurn, ToolCall

    calls = calls or []
    content: list[dict] = [{"type": "text", "text": text}] if text else []
    for cid, name, inp in calls:
        content.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
    return ModelTurn(
        content, [ToolCall(c, n, i) for c, n, i in calls], text, "tool_use" if calls else "end_turn", model, {}
    )
