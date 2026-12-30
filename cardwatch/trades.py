"""Simulate the positions the model would have taken, and judge each setup on what happened.

Walks forward through history one check date at a time. On each date the model sees only the
past. It opens a position when a card has a setup and passes every filter, and closes it when:
  stop          clean price fell 20% below entry
  pump flagged  the pump score reached 60 (the price is now being pushed; get out)
  time          held for 45 days
Entry is at the lowest ask (what you'd pay). Exit is at the clean price less a 15% selling cost
(fees and shipping). So a position must gain well over 15% just to break even.

Every setup is then graded on closed trades, split into an earlier and a later half:
  working      10+ trades, and profitable after costs in both halves
  not working  10+ trades, and lost money after costs
  unproven     fewer than 10 trades
A baseline shows what buying every filter-passing card (no setup needed) returned, so a setup
has to beat that to be worth anything.
"""
import json
import numpy as np
import pandas as pd
from .signals import PUMPED, SETUPS

HOLD_DAYS, STOP, COST, MIN_TRADES = 45, 0.20, 0.15, 10


def simulate(signal_dates, daily_by, dates, key_of, hold=HOLD_DAYS, stop=STOP, cost=COST):
    """signal_dates: list of (day_index, signals DataFrame), ascending. Returns (trades, baseline)."""
    open_, done, base = {}, [], []
    last = len(dates) - 1

    def close(cid, i, reason):
        t = open_.pop(cid)
        px = daily_by[cid]["clean_price"].to_numpy(float)[i]
        t.update(exit_date=str(dates[i]), exit_price=round(float(px), 2), exit_reason=reason, days_held=int(i - t["entry_i"]),
                 gross_return=round(float(px / t["entry_price"] - 1), 4),
                 net_return=round(float(px * (1 - cost) / t["entry_price"] - 1), 4), status="closed")
        done.append(t)

    for i, sig in signal_dates:
        sg = sig.set_index("card_id")
        for cid in list(open_):
            t = open_[cid]
            px = daily_by[cid]["clean_price"].to_numpy(float)[i]
            if px != px:
                continue
            if px <= t["entry_price"] * (1 - stop):
                close(cid, i, "stop")
            elif cid in sg.index and sg.at[cid, "pump_score"] >= PUMPED:
                close(cid, i, "pump flagged")
            elif i - t["entry_i"] >= hold:
                close(cid, i, "time")
        for r in sig.itertuples():
            if r.entry_price is None or r.entry_price != r.entry_price or r.entry_price <= 0:
                continue
            if r.passes_filters and i + hold <= last:
                p = daily_by[r.card_id]["clean_price"].to_numpy(float)[i + hold]
                if p == p:
                    base.append((i, r.card_id, float(p * (1 - cost) / r.entry_price - 1)))
            if r.would_buy and r.card_id not in open_:
                ups = json.loads(r.setups)
                open_[r.card_id] = {"card_id": r.card_id, "game_key": key_of.get(r.card_id, "default"), "entry_i": int(i),
                                    "entry_date": str(dates[i]), "entry_price": float(r.entry_price),
                                    "setups": sorted(ups), "why": "; ".join(ups.values()), "quality_at_entry": r.quality}
    for cid, t in open_.items():                       # still held at the end: mark to market
        px = daily_by[cid]["clean_price"].to_numpy(float)[last]
        t.update(exit_date=None, exit_price=round(float(px), 2) if px == px else None, exit_reason=None,
                 days_held=int(last - t["entry_i"]),
                 gross_return=round(float(px / t["entry_price"] - 1), 4) if px == px else None,
                 net_return=round(float(px * (1 - cost) / t["entry_price"] - 1), 4) if px == px else None, status="open")
        done.append(t)
    trades = pd.DataFrame(done)
    if len(trades):
        trades["setups"] = trades["setups"].map(json.dumps)
        trades = trades.sort_values(["entry_i", "card_id"]).reset_index(drop=True)
    return trades, pd.DataFrame(base, columns=["entry_i", "card_id", "net_return"])


def _stats(t):
    if t.empty:
        return {"trades": 0}
    r = t["net_return"]
    return {"trades": int(len(t)), "win_rate": round(float((r > 0).mean()), 2), "mean_net": round(float(r.mean()), 4),
            "median_net": round(float(r.median()), 4), "mean_gross": round(float(t["gross_return"].mean()), 4),
            "worst": round(float(r.min()), 4), "best": round(float(r.max()), 4), "avg_days_held": round(float(t["days_held"].mean()), 1)}


def summarize(trades, baseline, cost=COST, hold=HOLD_DAYS, stop=STOP):
    out = {"rules": {"hold_days": hold, "stop_loss": stop, "selling_cost": cost, "exit_when_pump_score_reaches": PUMPED},
           "baseline_buy_anything_that_passes_filters": None if baseline.empty else
           {"entries": int(len(baseline)), "mean_net": round(float(baseline["net_return"].mean()), 4),
            "win_rate": round(float((baseline["net_return"] > 0).mean()), 2)},
           "setups": {}, "by_game": {}, "by_exit": {}}
    if trades.empty:
        out["all"] = {"trades": 0}
        out["setups"] = {k: {"description": d, "trades": 0, "status": "unproven"} for k, d in SETUPS.items()}
        return out
    closed = trades[trades["status"] == "closed"]
    out["all"] = _stats(closed); out["open_positions"] = int((trades["status"] == "open").sum())
    cut = closed["entry_i"].median() if len(closed) else 0
    for k, desc in SETUPS.items():
        t = closed[closed["setups"].str.contains(f'"{k}"', regex=False)]
        s = {"description": desc, **_stats(t)}
        early, late = t[t["entry_i"] <= cut], t[t["entry_i"] > cut]
        s["earlier_half_mean_net"] = None if early.empty else round(float(early["net_return"].mean()), 4)
        s["later_half_mean_net"] = None if late.empty else round(float(late["net_return"].mean()), 4)
        if len(t) < MIN_TRADES:
            s["status"] = "unproven"
        elif s["mean_net"] > 0 and (s["earlier_half_mean_net"] or 0) > 0 and (s["later_half_mean_net"] or 0) > 0:
            s["status"] = "working"
        elif s["mean_net"] <= 0:
            s["status"] = "not working"
        else:
            s["status"] = "unproven"
        out["setups"][k] = s
    out["by_game"] = {g: _stats(t) for g, t in closed.groupby("game_key")}
    out["by_exit"] = {g: _stats(t) for g, t in closed.groupby("exit_reason")}
    return out


def setup_status(summary):
    return {k: {"status": v["status"], "trades": v.get("trades", 0), "mean_net": v.get("mean_net")}
            for k, v in summary.get("setups", {}).items()}
