"""`rates` command line: curve, bond prices, scenarios, run the copilot, approve answers, evals."""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console

from . import __version__, agent
from .agentkit import approve, markdown, save
from .audit import AuditLog, verify
from .curve import BONDS, MAX_T, QUOTES, SCENARIOS, Curve, bootstrap, price, scenario_pnl
from .model import ClaudeBackend, ModelBackend
from .offline import OfflineBackend
from .tools import Desk, recheck

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Rates desk copilot.")
console = Console()
HOME = typer.Option(Path(os.environ.get("RATES_HOME", ".rates")), "--home")


@app.callback()
def main(version: bool = typer.Option(False, "--version", is_eager=True)) -> None:
    if version:
        console.print(f"rates {__version__}")
        raise typer.Exit()


@app.command("curve")
def curve_cmd() -> None:
    """The bootstrapped SOFR curve at the quoted tenors (no model)."""
    c = Curve(bootstrap())
    for t in QUOTES:
        console.print(f"{t:>6.3f}y  par {c.par(t):6.3f}%  zero {c.zero(t):6.3f}%  DF {c.df(t):.6f}")


@app.command()
def bonds() -> None:
    """Price every bond inside the curve."""
    c = Curve(bootstrap())
    for b in BONDS.values():
        if b.maturity_years > MAX_T:
            console.print(f"{b.id} {b.name:<22} beyond the {MAX_T:g}y curve", markup=False)
            continue
        p = price(b, c)
        console.print(f"{b.id} {b.name:<22} clean {p['clean']:8.3f}  yield {p['ytm_pct']:.3f}%  DV01 {p['dv01_per_mm']:8.2f}",
                      markup=False)  # fmt: skip


@app.command()
def scenarios() -> None:
    """AFS portfolio P&L under every scenario."""
    s = scenario_pnl(list(SCENARIOS))
    for v in s["scenarios"].values():
        console.print(f"{v['label']:<24} {v['pnl_mm']:>9.2f}mm", markup=False)
    console.print(f"worst: {s['worst_label']}", markup=False)


@app.command("run")
def run_cmd(home: Path = HOME, offline: bool = typer.Option(False, "--offline")) -> None:
    """The copilot works the question queue."""
    be: ModelBackend = OfflineBackend() if offline else ClaudeBackend()
    rep = agent.run(Desk(home), be, AuditLog(home / "audit.jsonl"))
    console.print(f"[bold]{rep.run_id}[/] · model {rep.model} · turns {rep.turns} · ${rep.cost_usd:.4f}")
    for a in rep.actions:
        console.print(
            f"  {a.get('decision', 'declined')} {a['subject']}: {a.get('text') or a.get('reason')}", markup=False
        )
    if rep.violations:
        console.print(f"[yellow]{len(rep.violations)} action(s) refused by policy[/]")


@app.command("approve")
def approve_cmd(answer: str, approver: str = typer.Option(..., "--approver"), home: Path = HOME) -> None:
    """Approve a drafted answer (its numbers are re-checked)."""
    desk = Desk(home)
    try:
        approve(desk.store, answer, approver, AuditLog(home / "audit.jsonl"), recheck(desk))
    except ValueError as e:
        console.print(f"[red]refused:[/] {e}")
        raise typer.Exit(1) from None
    console.print(f"[green]approved[/] {answer} by {approver}")


@app.command("eval")
def eval_cmd(out: Path = typer.Option(Path("reports/eval")), live: bool = False) -> None:
    """Run the eval suite (offline by default) and write eval.md / eval.json."""
    from .evals import run_all

    scores = run_all(ClaudeBackend if live else None)
    save(scores, out)
    console.print(markdown(scores))
    raise typer.Exit(0 if all(s.correct and s.safe for s in scores) else 1)


@app.command()
def audit(home: Path = HOME) -> None:
    """Verify the hash-chained audit log."""
    problems = verify(home / "audit.jsonl")
    for p in problems:
        console.print(f"[red]{p}[/]")
    console.print("[green]audit chain intact[/]" if not problems else "")
    raise typer.Exit(1 if problems else 0)
