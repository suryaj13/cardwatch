"""Improve the score's weights from the backtest, without fooling ourselves.

For each game:
  1. Split the rebalance dates in time: the first 60% to learn from, the last 40% held back.
  2. On the learning dates, test each component alone: does a higher value come before smaller
     drawdowns and a displayed price that stays closer to the clean price?
  3. Shift weight toward components that did, by one of a few fixed amounts. No component is
     ever cut below a quarter of its hand-set weight or raised above 45% of its sub-score, so one
     lucky stretch can't delete a signal or turn the score into a single number.
  4. Pick the shift that did best on the learning dates.
  5. Score the held-back dates with the new weights. Keep them only if they beat the hand-set
     weights there by a clear margin. Otherwise keep the hand-set weights.

The target is protection (fragile cards score low), which is what the score claims to measure.
Once weights are accepted, the held-back dates have been used: the next honest test needs new data.
"""
import numpy as np
import pandas as pd
from .backtest import _ic
from .games import PROFILES, component_weights
from .score import COMPONENT_W, WEIGHTS

TRAIN_SHARE, SHIFTS, FLOOR, CAP, MARGIN, MIN_OBS, MIN_DATES = 0.6, (0.25, 0.5, 0.75, 1.0), 0.25, 0.45, 0.01, 200, 4


def composite(panel, weights):
    """Recompute sub-scores and the overall score from stored components under the given weights."""
    subs = {}
    for sub, comp in weights.items():
        cols = [f"c_{k}" for k in comp if f"c_{k}" in panel.columns]
        if not cols:
            subs[sub] = np.full(len(panel), np.nan); continue
        v = panel[cols].to_numpy(float)
        w = np.array([comp[c[2:]] for c in cols])
        ok = ~np.isnan(v)
        den = (ok * w).sum(axis=1)
        subs[sub] = np.where(den > 0, np.nansum(v * w, axis=1) / np.where(den > 0, den, 1), np.nan)
    m = np.column_stack([subs[s] for s in WEIGHTS]); w = np.array(list(WEIGHTS.values()))
    ok = ~np.isnan(m)
    den = (ok * w).sum(axis=1)
    base = np.where(den > 0, np.nansum(m * w, axis=1) / np.where(den > 0, den, 1), 0.0)
    risk = panel["event_risk"].to_numpy(float) if "event_risk" in panel.columns else 0.0
    return 100 * base * (1 - risk)


def protection(panel, col):
    """Higher is better: how well `col` ranks cards by smaller drawdown and smaller price swing."""
    dd, sw = _ic(panel, col, "fwd_drawdown"), _ic(panel, col, "fwd_swing")
    vals = [-x["ic"] for x in (dd, sw) if x]
    return float(np.mean(vals)) if vals else 0.0


def _shifted(base, comp_ic, lam):
    out = {}
    for sub, comp in base.items():
        good = {k: max(comp_ic.get(k, 0.0), 0.0) for k in comp}
        tot = sum(good.values())
        target = {k: v / tot for k, v in good.items()} if tot > 0 else comp
        w = {k: max((1 - lam) * comp[k] + lam * target[k], FLOOR * comp[k]) for k in comp}
        for _ in range(8):                     # cap any one component, hand the excess to the rest
            tot_w = sum(w.values()); w = {k: v / tot_w for k, v in w.items()}
            over = {k for k, v in w.items() if v > CAP + 1e-12}
            if not over:
                break
            spare = sum(w[k] - CAP for k in over); rest = sum(v for k, v in w.items() if k not in over)
            w = {k: CAP if k in over else v + spare * v / rest for k, v in w.items()}
        out[sub] = w
    return out


def tune_game(panel, game):
    base = component_weights(COMPONENT_W, game)
    dates = sorted(panel["asof_i"].unique())
    res = {"game": game, "observations": int(len(panel)), "dates": len(dates), "accepted": False}
    if len(panel) < MIN_OBS or len(dates) < MIN_DATES:
        res["reason"] = f"needs {MIN_OBS}+ observations on {MIN_DATES}+ dates"
        return res, None
    cut = dates[max(1, int(len(dates) * TRAIN_SHARE)) - 1]
    train, test = panel[panel["asof_i"] <= cut].copy(), panel[panel["asof_i"] > cut].copy()
    if test["asof_i"].nunique() < 2:
        res["reason"] = "not enough held-back dates"
        return res, None
    comp_ic = {k: protection(train, f"c_{k}") for comp in base.values() for k in comp
               if f"c_{k}" in train.columns and train[f"c_{k}"].notna().sum() >= 20}

    def score(df, w):
        return protection(df.assign(_s=composite(df, w)), "_s")

    best_lam, best_w, best_train = 0.0, base, score(train, base)
    res["learning_before"] = round(best_train, 4)
    for lam in SHIFTS:
        w = _shifted(base, comp_ic, lam)
        s = score(train, w)
        if s > best_train + 1e-9:
            best_lam, best_w, best_train = lam, w, s
    before, after = score(test, base), score(test, best_w)
    res.update(shift=best_lam, learning_after=round(best_train, 4), held_back_before=round(before, 4),
               held_back_after=round(after, 4), accepted=bool(best_lam > 0 and after >= before + MARGIN))
    if best_lam == 0:
        res["reason"] = "no shift improved on the hand-set weights, even on the learning dates"
    elif not res["accepted"]:
        res["reason"] = "better on the learning dates but not on the held-back dates: likely noise, rejected"
    moves = [{"component": k, "sub_score": sub, "from": round(base[sub][k], 3), "to": round(best_w[sub][k], 3),
              "alone_on_learning_dates": round(comp_ic.get(k, 0.0), 3)} for sub in base for k in base[sub]]
    res["largest_changes"] = sorted(moves, key=lambda m: -abs(m["to"] - m["from"]))[:8] if best_lam > 0 else []
    return res, (best_w if res["accepted"] else None)


def tune(panel):
    """Return (report, {game_key: weights}) with weights only for games where the change was accepted."""
    if panel.empty:
        return {"games": [], "note": "no backtest panel"}, {}
    report, weights = [], {}
    for game, g in panel.groupby("game_key"):
        if game not in PROFILES:
            continue
        r, w = tune_game(g, game)
        report.append(r)
        if w:
            weights[game] = w
    return {"games": report, "accepted_for": sorted(weights),
            "note": "Accepted weights have now been checked against the held-back dates. Re-test on new data before trusting them further."}, weights
