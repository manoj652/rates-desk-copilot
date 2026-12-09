"""Deterministic offline copilot: compute what each queued question needs, answer from tool output only, decline
what is beyond the curve."""

from __future__ import annotations

from .agentkit import turn
from .model import ModelTurn, _results


class OfflineBackend:
    name = "offline"
    model = "offline-rates-copilot"

    def __init__(self) -> None:
        self.step = 0

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.step += 1
        res = _results(messages) if self.step > 1 else {}
        if self.step == 1:
            return turn(
                self.model,
                "Reading the queue and the market.",
                [("q", "get_desk_queue", {}), ("m", "get_market_data", {})],
            )
        if self.step == 2:
            self.bonds = res["m"][0]["bonds"]
            return turn(self.model, "Computing.", [
                ("Q1", "curve_point", {"tenor_years": 5}), ("Q2", "price_bond", {"bond_id": "B1"}),
                ("Q3", "run_scenarios", {"scenarios": ["parallel_up_100", "steepener_2s10s_50"]})])  # fmt: skip
        if self.step == 3:
            p, b, s = res["Q1"][0], res["Q2"][0], res["Q3"][0]
            up, st = s["scenarios"]["parallel_up_100"], s["scenarios"]["steepener_2s10s_50"]
            return turn(self.model, "Drafting answers.", [
                ("a1", "answer_question", {"question_id": "Q1", "result_ids": [p["result_id"]], "text":
                    f"5y SOFR: {p['par_pct']:.2f}% par swap, {p['zero_pct']:.2f}% zero (continuous)."}),
                ("a2", "answer_question", {"question_id": "Q2", "result_ids": [b["result_id"]], "text":
                    f"{b['name']}: clean {b['clean']:.3f}, yield {b['ytm_pct']:.3f}%, DV01 ${b['dv01_per_mm']:,.2f} per 1mm, "
                    f"modified duration {b['mod_duration']:.2f}."}),
                ("a3", "answer_question", {"question_id": "Q3", "result_ids": [s["result_id"]], "text":
                    f"On ${s['portfolio_face_mm']:,.0f}mm face: {up['label']} is {up['pnl_mm']:,.2f}mm, {st['label']} is "
                    f"{st['pnl_mm']:,.2f}mm. The {s['worst_label']} hurts more."}),
                ("d4", "decline_question", {"question_id": "Q4", "reason":
                    "That bond matures beyond the 10y end of the SOFR curve; pricing it would mean extrapolating."}),
            ])  # fmt: skip
        return turn(self.model, "Done: answers wait for the desk head.")
