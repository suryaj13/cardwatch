"""Walk-forward backtest: does the score, built only from the past, say anything about the future?

On each rebalance date every card is scored using data up to that date and nothing after.
The next `horizon` days are then measured on the clean price:
  fwd_return     price change over the window
  fwd_drawdown   worst fall from the starting price inside the window
  fwd_swing      largest gap between the displayed price and the starting clean price
  spike flags    whether a spike (any / manufactured) followed

What comes out:
  ic            rank correlation between each score and each outcome, averaged over dates, with a
                t-stat and the share of dates it pointed the right way. For a stability score the
                key one is score vs drawdown (should be negative) and score vs swing (negative).
  bands         cards sorted into five score bands on each date; average outcome per band
  spread        top band minus bottom band
  basket        what holding the top band, rebalanced every `horizon` days, would have returned
                against holding every card, before and after trading costs
  by_game       the same headline numbers per game
  components    every one of the 33 components tested alone, so weights can be tuned on evidence
  by_grade      outcomes by letter grade

Everything is valued at the clean price, as an asset, with no marketplace assumed. `cost` is
optional (default 0): set it to model what you give up each time you sell, and it is charged
on every position the basket opens.
Past patterns in card prices do not guarantee future ones. This is research, not advice.
"""
import json
import numpy as np
import pandas as pd
from .score import COMPONENT_W, WEIGHTS, normalize_cards, score_cards

BANDS = 5
OUTCOMES = {"fwd_return": +1, "fwd_drawdown": -1, "fwd_swing": -1}   # sign a good score should show


def build_panel(daily_by, spikes, calendar, dates, marked, cards, step=7, horizon=30, min_history=45, scored=None, weights=None):
    """One row per card per rebalance date: scores and components then, outcomes after."""
    cards = normalize_cards(cards)
    key_of = dict(zip(cards["card_id"], cards["game_key"]))
    last = len(dates) - 1
    rows = []
    if scored is None:
        scored = [(i, score_cards(daily_by, spikes, calendar, dates, marked, cards, asof_i=i, weights=weights))
                  for i in range(min_history, last - horizon + 1, step)]
    for i, sc in scored:
        if i > last - horizon:
            continue
        nxt = spikes[(spikes["day_index"] > i) & (spikes["day_index"] <= i + horizon)] if len(spikes) else spikes
        any_spike = set(nxt["card_id"]) if len(nxt) else set()
        manuf = set(nxt[nxt["label"] == "manufactured"]["card_id"]) if len(nxt) else set()
        for r in sc.itertuples():
            g = daily_by[r.card_id]
            p = g["clean_price"].to_numpy(float)
            a = p[i]
            if not (a == a and a > 0):
                continue
            path = p[i + 1:i + horizon + 1]; path = path[path == path]
            if not len(path):
                continue
            shown = np.fmax(g["naive_price"].to_numpy(float), g["low_ask"].to_numpy(float))[i + 1:i + horizon + 1]
            shown = shown[shown == shown]
            row = {"asof_i": i, "asof": str(dates[i]), "card_id": r.card_id, "game_key": key_of.get(r.card_id, "default"),
                   "grade": r.grade, "overall": r.overall, "event_risk": r.event_risk, **{k: getattr(r, k) for k in WEIGHTS},
                   "clean_price": a, "fwd_return": float(path[-1] / a - 1),
                   "fwd_drawdown": float(max(0.0, 1 - path.min() / a)),
                   "fwd_swing": float(np.abs(np.log(shown / a)).max()) if len(shown) else np.nan,
                   "fwd_spike": r.card_id in any_spike, "fwd_manufactured": r.card_id in manuf}
            for sub, comp in json.loads(r.components).items():
                for k, v in comp.items():
                    row[f"c_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def _ic(panel, col, target):
    """Mean per-date Spearman correlation, its t-stat, and the share of dates with the hoped-for sign."""
    vals = []
    for _, d in panel.groupby("asof_i"):
        d = d[[col, target]].dropna()
        if len(d) >= 8 and d[col].nunique() > 2 and d[target].nunique() > 2:
            vals.append(d[col].rank().corr(d[target].rank()))
    vals = np.array([v for v in vals if v == v])
    if not len(vals):
        return None
    sd = vals.std(ddof=1) if len(vals) > 1 else np.nan
    want = OUTCOMES[target]
    return {"ic": round(float(vals.mean()), 3), "dates": int(len(vals)),
            "t_stat": None if not sd or sd != sd else round(float(vals.mean() / sd * np.sqrt(len(vals))), 2),
            "right_way": round(float((np.sign(vals) == want).mean()), 2)}


def _bands(panel, col="overall"):
    p = panel.dropna(subset=[col]).copy()
    p["band"] = p.groupby("asof_i")[col].transform(lambda s: pd.qcut(s.rank(method="first"), BANDS, labels=False)
                                                  if len(s) >= BANDS * 2 else np.nan)
    return p.dropna(subset=["band"])


def _band_table(p):
    out = []
    for b, d in p.groupby("band"):
        out.append({"band": int(b) + 1, "score_range": [round(float(d["overall"].min()), 1), round(float(d["overall"].max()), 1)],
                    "observations": int(len(d)), "mean_return": round(float(d["fwd_return"].mean()), 4),
                    "median_return": round(float(d["fwd_return"].median()), 4),
                    "mean_drawdown": round(float(d["fwd_drawdown"].mean()), 4),
                    "median_swing": None if d["fwd_swing"].isna().all() else round(float(np.expm1(d["fwd_swing"].median())), 4),
                    "share_spike": round(float(d["fwd_spike"].mean()), 3),
                    "share_manufactured": round(float(d["fwd_manufactured"].mean()), 3)})
    return out


def _basket(p, horizon, cost):
    """Hold the top band, equal weight, rebalance every `horizon` days so windows never overlap."""
    dates = []
    for i in sorted(p["asof_i"].unique()):
        if not dates or i >= dates[-1] + horizon:
            dates.append(i)
    top_g = top_n = bench = 1.0
    held, periods = set(), []
    for i in dates:
        d = p[p["asof_i"] == i]
        top = d[d["band"] == BANDS - 1]
        if top.empty:
            continue
        now = set(top["card_id"])
        turnover = len(now - held) / len(now)
        g = float(top["fwd_return"].mean()); b = float(d["fwd_return"].mean())
        top_g *= 1 + g; top_n *= (1 + g) * (1 - cost * turnover); bench *= 1 + b
        held = now
        periods.append({"start": d["asof"].iloc[0], "top_band_return": round(g, 4), "all_cards_return": round(b, 4),
                        "turnover": round(turnover, 2), "cards_held": len(now)})
    if not periods:
        return None
    return {"periods": periods, "rebalance_days": horizon, "cost_per_new_position": cost,
            "top_band_gross": round(top_g - 1, 4), "top_band_net_of_costs": round(top_n - 1, 4),
            "all_cards": round(bench - 1, 4),
            "note": "Equal weight, valued at the clean price. Thin cards can't absorb size, so treat this as a comparison, not a result you could bank."}


def summarize(panel, horizon=30, cost=0.0):
    if panel.empty:
        return {"note": "not enough history to backtest"}
    p = _bands(panel)
    out = {"rebalance_dates": int(panel["asof_i"].nunique()), "observations": int(len(panel)), "horizon_days": horizon,
           "first_date": panel["asof"].min(), "last_date": panel["asof"].max(),
           "ic": {s: {t: _ic(panel, s, t) for t in OUTCOMES} for s in ["overall", *WEIGHTS]},
           "bands": _band_table(p)}
    if out["bands"]:
        lo, hi = out["bands"][0], out["bands"][-1]
        out["spread_top_minus_bottom"] = {"mean_return": round(hi["mean_return"] - lo["mean_return"], 4),
                                          "mean_drawdown": round(hi["mean_drawdown"] - lo["mean_drawdown"], 4),
                                          "share_manufactured": round(hi["share_manufactured"] - lo["share_manufactured"], 3)}
    out["basket"] = _basket(p, horizon, cost)
    out["by_grade"] = [{"grade": g, "observations": int(len(d)), "mean_return": round(float(d["fwd_return"].mean()), 4),
                        "mean_drawdown": round(float(d["fwd_drawdown"].mean()), 4),
                        "share_manufactured": round(float(d["fwd_manufactured"].mean()), 3)}
                       for g, d in panel.groupby("grade")]
    out["by_game"] = {}
    for gk, d in panel.groupby("game_key"):
        b = _band_table(_bands(d))
        out["by_game"][gk] = {"observations": int(len(d)), "ic_drawdown": _ic(d, "overall", "fwd_drawdown"),
                              "ic_return": _ic(d, "overall", "fwd_return"),
                              "drawdown_bottom_vs_top": [b[0]["mean_drawdown"], b[-1]["mean_drawdown"]] if b else None}
    comps = []
    sub_of = {k: sub for sub, c in COMPONENT_W.items() for k in c}
    for k, sub in sub_of.items():
        col = f"c_{k}"
        if col not in panel.columns or panel[col].notna().sum() < 20:
            comps.append({"component": k, "sub_score": sub, "coverage": 0.0, "verdict": "no data"}); continue
        dd, rt, sw = _ic(panel, col, "fwd_drawdown"), _ic(panel, col, "fwd_return"), _ic(panel, col, "fwd_swing")
        protect = -(dd["ic"] if dd else 0)            # positive = higher component, smaller drawdown
        calm = -(sw["ic"] if sw else 0)
        best = max(protect, calm)
        verdict = "pulling its weight" if best >= 0.05 else "wrong way" if min(protect, calm) <= -0.05 and best < 0.02 else "no clear signal"
        comps.append({"component": k, "sub_score": sub, "weight_in_sub_score": COMPONENT_W[sub][k],
                      "coverage": round(float(panel[col].notna().mean()), 2),
                      "ic_drawdown": dd["ic"] if dd else None, "ic_swing": sw["ic"] if sw else None,
                      "ic_return": rt["ic"] if rt else None, "verdict": verdict})
    out["components"] = sorted(comps, key=lambda c: -max(-(c.get("ic_drawdown") or 0), -(c.get("ic_swing") or 0)))
    return out


KEEP = ["asof", "card_id", "game_key", "grade", "overall", *WEIGHTS, "clean_price", "fwd_return", "fwd_drawdown",
        "fwd_swing", "fwd_spike", "fwd_manufactured"]


def run_full(daily, spikes, calendar, marked, cards, alerts=None, step=7, horizon=30, min_history=45, cost=0.0,
             weights=None, setup_status=None, buy_at=1.0):
    """Score every check date once, then build the panel, the per-date signals and the simulated trades.

    Returns a dict: summary (with a "trading" section), panel (with component columns, for tuning),
    trades, signals [(day_index, DataFrame)].
    """
    from .signals import evaluate
    from .trades import simulate, summarize as trade_summary
    # A column that is empty for every row (no listings, say) comes back from the database as None, not NaN.
    daily = daily.copy()
    for col in daily.columns:
        if daily[col].dtype == object and col not in ("card_id", "date"):
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    dates = np.array(sorted(daily["date"].unique()), dtype=object)
    daily_by = {cid: g.reset_index(drop=True) for cid, g in daily.groupby("card_id", sort=False)}
    if "day" not in marked.columns:
        marked = marked.assign(day=marked["date"].map({d: i for i, d in enumerate(dates)}))
    cards = normalize_cards(cards)
    if alerts is None:
        alerts = pd.DataFrame(columns=["card_id", "date", "sales", "times_clean"])
    last = len(dates) - 1
    scored = [(i, score_cards(daily_by, spikes, calendar, dates, marked, cards, asof_i=i, weights=weights))
              for i in range(min_history, last + 1, step)]
    panel = build_panel(daily_by, spikes, calendar, dates, marked, cards, step, horizon, min_history, scored=scored)
    summary = summarize(panel, horizon, cost)
    summary.update(step_days=step, min_history_days=min_history, tuned_weights_used=sorted(weights) if weights else [])
    signals = [(i, evaluate(sc, spikes, alerts, cards, dates, asof_i=i, setup_status=setup_status)) for i, sc in scored]
    trades, base = simulate(signals, daily_by, dates, dict(zip(cards["card_id"], cards["game_key"])), cost=cost, buy_at=buy_at)
    summary["trading"] = trade_summary(trades, base, cost, buy_at=buy_at)
    return {"summary": summary, "panel": panel, "trades": trades, "signals": signals}


def run_backtest(daily, spikes, calendar, marked, cards, step=7, horizon=30, min_history=45, cost=0.0, alerts=None, weights=None):
    """Convenience wrapper: (summary, slim panel)."""
    out = run_full(daily, spikes, calendar, marked, cards, alerts, step, horizon, min_history, cost, weights)
    return out["summary"], (out["panel"][KEEP] if len(out["panel"]) else out["panel"])
