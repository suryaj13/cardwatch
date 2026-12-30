"""Simulate the positions the model would have taken, and judge each setup on what happened.

Cards are treated as assets valued at their clean price, the way people who buy and sell in
person, at shows or between collectors think about them. No marketplace is assumed.

Walks forward through history one check date at a time. On each date the model sees only the
past. It opens a position when a card has a setup and passes every filter, and closes it when:
  stop          clean price fell 20% below entry
  pump flagged  the pump score reached 60 (the price is now being pushed; step aside)
  time          held for 45 days
Entry and exit are both at the clean price, so a position's return is the change in what the
card is worth. Two optional knobs model how you actually transact:
  buy_at  the share of fair value you pay (1.0 = full value; 0.8 = a dealer-style 80% buy)
  cost    what you give up when you sell (0 = none; 0.15 = roughly a marketplace's fees)

Every setup is then graded on closed positions, split into an earlier and a later half:
  working      10+ positions, gained in both halves, and beat the baseline
  not working  10+ positions, and lost value or did no better than the baseline
  unproven     fewer than 10 positions
The baseline is what holding any filter-passing card for the same period returned. A setup has
to beat it, because a rising market lifts everything.
"""
import json
import numpy as np
import pandas as pd
from .signals import PUMPED, SETUPS

HOLD_DAYS, STOP, COST, BUY_AT, MIN_TRADES = 45, 0.20, 0.0, 1.0, 10


def simulate(signal_dates, daily_by, dates, key_of, hold=HOLD_DAYS, stop=STOP, cost=COST, buy_at=BUY_AT):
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
            if px <= t["fair_price_at_entry"] * (1 - stop):
                close(cid, i, "stop")
            elif cid in sg.index and sg.at[cid, "pump_score"] >= PUMPED:
                close(cid, i, "pump flagged")
            elif i - t["entry_i"] >= hold:
                close(cid, i, "time")
        for r in sig.itertuples():
            if r.fair_price is None or r.fair_price != r.fair_price or r.fair_price <= 0:
                continue
            entry = float(r.fair_price) * buy_at
            if r.passes_filters and i + hold <= last:
                p = daily_by[r.card_id]["clean_price"].to_numpy(float)[i + hold]
                if p == p:
                    base.append((i, r.card_id, float(p * (1 - cost) / entry - 1)))
            if r.would_buy and r.card_id not in open_:
                ups = json.loads(r.setups)
                open_[r.card_id] = {"card_id": r.card_id, "game_key": key_of.get(r.card_id, "default"), "entry_i": int(i),
                                    "entry_date": str(dates[i]), "entry_price": round(entry, 4), "fair_price_at_entry": float(r.fair_price),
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


def summarize(trades, baseline, cost=COST, hold=HOLD_DAYS, stop=STOP, buy_at=BUY_AT):
    out = {"rules": {"hold_days": hold, "stop_loss": stop, "selling_cost": cost, "buy_at_share_of_fair_value": buy_at,
                     "exit_when_pump_score_reaches": PUMPED, "priced_at": "clean price"},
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
    bench = float(baseline["net_return"].mean()) if len(baseline) else 0.0
    for k, desc in SETUPS.items():
        t = closed[closed["setups"].str.contains(f'"{k}"', regex=False)]
        s = {"description": desc, **_stats(t)}
        early, late = t[t["entry_i"] <= cut], t[t["entry_i"] > cut]
        s["earlier_half_mean_net"] = None if early.empty else round(float(early["net_return"].mean()), 4)
        s["later_half_mean_net"] = None if late.empty else round(float(late["net_return"].mean()), 4)
        s["vs_baseline"] = None if t.empty else round(s["mean_net"] - bench, 4)
        if len(t) < MIN_TRADES:
            s["status"] = "unproven"
        elif (s["mean_net"] > max(bench, 0) and (s["earlier_half_mean_net"] or 0) > 0 and (s["later_half_mean_net"] or 0) > 0):
            s["status"] = "working"
        elif s["mean_net"] <= max(bench, 0):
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
