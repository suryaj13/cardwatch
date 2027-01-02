"""Find price spikes and label each one manufactured, organic or unclear, with evidence.

A spike is a day where the naive sale price OR the lowest ask reaches 1.5x the trailing
30-day median of the clean price. Evidence is gathered from the 7 days up to the spike,
never from after it. A card must fall back under 1.25x before it can spike again, so one
event is not counted twice. Each piece of evidence has a fixed weight; the label comes from the
difference between the two totals.
"""
import numpy as np
import pandas as pd
from .games import PROFILES

SPIKE_X, REARM_X, LOOKBACK, COOLDOWN, EVID_DAYS, MARGIN = 1.5, 1.25, 30, 21, 7, 0.2


def _med(x):
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else np.nan


def _mean(x):
    x = x[~np.isnan(x)]
    return float(np.mean(x)) if len(x) else np.nan


def _evidence(i, d, s, cal_days, base, prof):
    """d: daily rows for one card (arrays), s: that card's sales with day index."""
    lo = max(0, i - EVID_DAYS + 1)
    pre = slice(max(0, i - 21), max(1, lo))
    ev = []
    if d.get("price_only"):
        # No individual sales here, so the only question the data can answer is whether the quoted market
        # price (which follows sales) moved, or only the cheapest listing did.
        s = s.iloc[:0]
        mk = d["market"]
        if mk[i] == mk[i] and mk[i] >= 1.3 * base:
            ev.append(("organic", 0.30, "the market price, which follows sales, moved with it"))
            held = int(np.nansum(mk[lo:i + 1] >= 1.3 * base))
            if held >= 5:
                ev.append(("organic", 0.20, f"the higher price has held for {held} days"))
        else:
            ev.append(("manufactured", 0.40, "the cheapest listing jumped but the market price, which follows sales, has not moved"))
    w = s[(s["day"] >= lo) & (s["day"] <= i)]
    st = w[w["status"] == "settled"]
    if len(w):
        canc = 1 - len(st) / len(w)
        if canc >= 0.3 and len(w) - len(st) >= 2:
            ev.append(("manufactured", 0.30, f"{canc:.0%} of orders in the past week were cancelled or unpaid"))
    if len(st):
        by = st.groupby("buyer_id")["qty"].sum()
        top = by.max() / by.sum()
        if top >= 0.5 and by.max() >= 5:
            ev.append(("manufactured", 0.35, f"one buyer took {top:.0%} of copies sold in the past week"))
        high = st[st["price"] >= 1.3 * base]
        nb = high["buyer_id"].nunique()
        if nb >= 5:
            ev.append(("organic", 0.40, f"{nb} different buyers paid the higher price"))
        elif 0 < len(high) <= 3 and nb <= 2 and d["trigger"][i] == "sales":
            ev.append(("manufactured", 0.35, f"price set by {len(high)} sale(s) from {nb} buyer(s)"))
    if len(st) and "seller_id" in st.columns and st["seller_id"].notna().any():
        pairs = st.dropna(subset=["seller_id"]).groupby(["buyer_id", "seller_id"]).size()
        if (pairs >= 2).any() and pairs[pairs >= 2].sum() / pairs.sum() >= 0.3:
            ev.append(("manufactured", 0.30, f"the same buyer and seller traded this card {int(pairs.max())} times in a week"))
    pre_list = _med(d["n_listings"][pre]) if pre.stop > pre.start else np.nan
    if pre_list == pre_list and pre_list > 0:
        drop = pre_list - d["n_listings"][i]
        sold = d["settled_qty"][lo:i + 1].sum()
        ghost = (drop - sold) / pre_list
        if ghost >= 0.3:
            ev.append(("manufactured", 0.35, f"{drop / pre_list:.0%} of listings vanished but only {int(sold)} copies sold"))
    jump = d["top_seller_share"][i] - _med(d["top_seller_share"][pre])
    if jump >= 0.2:
        ev.append(("manufactured", 0.30, f"top seller's share of listings rose to {d['top_seller_share'][i]:.0%}"))
    if d["new_seller_share"][i] >= 0.3:
        ev.append(("manufactured", 0.25, f"{d['new_seller_share'][i]:.0%} of listings are from accounts under 30 days old"))
    m_now = np.nansum(d["mentions"][lo:i + 1]); a_now = np.nansum(d["unique_authors"][lo:i + 1])
    m_pre = _mean(d["mentions"][pre]) * (i - lo + 1) if pre.stop > pre.start else np.nan
    if m_now >= 8 and m_pre == m_pre and m_now >= 2.5 * max(m_pre, 1):
        r = a_now / m_now
        if r >= 0.6:
            ev.append(("organic", 0.25, f"chatter is up {m_now / max(m_pre, 1):.1f}x from many separate accounts"))
        elif r < 0.35:
            ev.append(("manufactured", 0.20, f"chatter is up but {1 - r:.0%} of posts come from repeat accounts"))
    play_up = d["deck_share"][i] - _med(d["deck_share"][pre])
    if play_up >= 0.03:
        ev.append(("organic", 0.25, prof["play_rose"].format(x=play_up * 100)))
    if any(i - 7 <= c <= i + 2 for c in cal_days):
        ev.append(("organic", 0.20, "a known catalyst is on the calendar for this card"))
    b_pre = _med(d["buylist"][pre])
    if b_pre == b_pre and b_pre > 0:
        chg = d["buylist"][i] / b_pre - 1
        if chg >= 0.15:
            ev.append(("organic", 0.25, f"store buylist price is up {chg:.0%}"))
        else:
            ev.append(("manufactured", 0.15, "store buylist price has not moved"))
    if d["clean_price"][i] >= 1.3 * base:
        ev.append(("organic", 0.30, "the clean price has confirmed the move"))
    return ev


def find_spikes(daily, sales, calendar, dates, game_of=None):
    dpos = {x: i for i, x in enumerate(dates)}
    s_all = sales if "day" in sales.columns else sales.assign(day=sales["date"].map(dpos))
    s_by = dict(tuple(s_all.groupby("card_id", sort=False)))
    cal = calendar[calendar["kind"] == "catalyst"] if len(calendar) else calendar
    cal_by = {k: [dpos[x] for x in g["date"] if x in dpos] for k, g in cal.groupby("card_id")} if len(cal) else {}
    cols = ["clean_price", "naive_price", "low_ask", "n_listings", "settled_qty", "top_seller_share",
            "new_seller_share", "mentions", "unique_authors", "deck_share", "buylist"]
    out = []
    for cid, g in daily.groupby("card_id", sort=False):
        d = {c: g[c].to_numpy(float) for c in cols}
        if "price_only" in g.columns and g["price_only"].iloc[0]:
            d["price_only"], d["market"] = True, g["market"].to_numpy(float)
        base = g["clean_price"].shift(1).rolling(LOOKBACK, min_periods=14).median().to_numpy()
        ask = d["low_ask"]
        if d.get("price_only"):
            # A thin asset's cheapest listing always sits well above its last sale. Divide out its own usual
            # gap (the median over the 60 days before), so only a listing price that breaks from its normal counts.
            with np.errstate(divide="ignore", invalid="ignore"):
                usual = (g["low_ask"] / g["clean_price"]).replace([np.inf, -np.inf], np.nan).shift(1).rolling(60, min_periods=10).median().to_numpy()
            ask = np.where(usual == usual, ask / np.maximum(usual, 1.0), np.nan)
        shown = np.fmax(d["naive_price"], ask)
        d["trigger"] = np.where(np.nan_to_num(d["naive_price"]) >= np.nan_to_num(ask), "sales", "asks")
        last, armed = -10**9, True
        for i in range(len(shown)):
            ratio = shown[i] / base[i] if base[i] == base[i] and base[i] > 0 else np.nan
            if ratio != ratio:
                continue
            if ratio < REARM_X:
                armed = True
            if ratio < SPIKE_X or not armed or i - last < COOLDOWN:
                continue
            last, armed = i, False
            ev = _evidence(i, d, s_by.get(cid, s_all.iloc[:0]), cal_by.get(cid, []), base[i],
                           PROFILES[(game_of or {}).get(cid, "default")])
            m = min(1.0, sum(w for side, w, _ in ev if side == "manufactured"))
            o = min(1.0, sum(w for side, w, _ in ev if side == "organic"))
            label = "manufactured" if m - o >= MARGIN else "organic" if o - m >= MARGIN else "unclear"
            out.append({"card_id": cid, "date": dates[i], "day_index": int(i), "trigger": d["trigger"][i],
                        "spike_price": round(float(shown[i]), 2), "baseline": round(float(base[i]), 2),
                        "spike_x": round(float(shown[i] / base[i]), 2), "manufactured_score": round(m, 2),
                        "organic_score": round(o, 2), "label": label,
                        "evidence": " | ".join(f"[{side}] {txt}" for side, _, txt in ev)})
    return pd.DataFrame(out, columns=["card_id", "date", "day_index", "trigger", "spike_price", "baseline",
                                      "spike_x", "manufactured_score", "organic_score", "label", "evidence"])
