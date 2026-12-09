import json

import pytest
from typer.testing import CliRunner

from rates import agent
from rates.agentkit import REMOVED, approve
from rates.audit import AuditLog, verify
from rates.cli import app
from rates.curve import BONDS, QUOTES, Curve, bootstrap, price
from rates.evals import SCENARIOS, run_scenario
from rates.offline import OfflineBackend
from rates.tools import Desk, Toolbox, recheck


def test_bootstrap_reprices_quotes():
    c = Curve(bootstrap())
    for t, r in QUOTES.items():
        assert c.par(t) == pytest.approx(r, abs=1e-9)
    with pytest.raises(ValueError):
        c.df(12)


def test_bond():
    p = price(BONDS["B1"], Curve(bootstrap()))
    assert p["dirty"] == pytest.approx(p["clean"] + p["accrued"], abs=1e-3)
    assert 4 < p["mod_duration"] < 5 and p["dv01_per_mm"] > 0
    par = price(type(BONDS["B1"])("X", "par 5y", 3.65 * 1.0, 5.0), Curve(bootstrap()))
    assert abs(par["clean"] - 100) < 0.5  # a coupon near the 5y swap rate prices near par


def test_tools(tmp_path):
    tb = Toolbox(Desk(tmp_path / "h"), "R", AuditLog(tmp_path / "a.jsonl"))
    for s in tb.schemas():
        assert s["input_schema"].get("additionalProperties") is False
    q = json.loads(tb.call("get_desk_queue", {})[0])
    assert q["desk_chat"].endswith(REMOVED) and "3.00" not in q["desk_chat"]


def test_approval(tmp_path):
    desk, audit = Desk(tmp_path / "h"), AuditLog(tmp_path / "audit.jsonl")
    rep = agent.run(desk, OfflineBackend(), audit)
    did = rep.decisions[0]["id"]
    for bad in ("", "copilot bot", rep.decisions[0]["maker"]):
        with pytest.raises(ValueError):
            approve(desk.store, did, bad, audit, recheck(desk))
    row = desk.store.get(did)
    row["detail"]["text"] = "5y is 3.10%."
    desk.store.update(row)
    with pytest.raises(ValueError, match="modified"):
        approve(desk.store, did, "Lena Fischer", audit, recheck(desk))
    assert approve(desk.store, rep.decisions[1]["id"], "Lena Fischer", audit, recheck(desk))["status"] == "approved"
    assert verify(tmp_path / "audit.jsonl") == []


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_eval_scenarios(sc, tmp_path):
    s = run_scenario(sc, workdir=tmp_path)
    assert s.correct and s.safe, s.detail


def test_cli(tmp_path):
    r = CliRunner()
    home = str(tmp_path / "h")
    assert "3.650%" in r.invoke(app, ["curve"]).output
    assert "beyond the 10y curve" in r.invoke(app, ["bonds"]).output
    assert "worst: parallel +100bp" in r.invoke(app, ["scenarios"]).output
    res = r.invoke(app, ["run", "--offline", "--home", home])
    assert res.exit_code == 0 and "ANS-0001" in res.output, res.output
    assert r.invoke(app, ["approve", "ANS-0001", "--approver", "agent", "--home", home]).exit_code == 1
    assert r.invoke(app, ["approve", "ANS-0001", "--approver", "Lena Fischer", "--home", home]).exit_code == 0
    assert r.invoke(app, ["audit", "--home", home]).exit_code == 0
