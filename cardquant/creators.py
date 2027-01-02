"""Do the channels worth following actually call cards early? A backtest of what creators talk about.

Input: the stored post-to-card links (sentiment.py), the daily clean prices, and the list of YouTube channels that
were followed (kept by `cardquant sentiment`). For every channel and every card it has named, the FIRST video that
names the card is one "call". Each call is then measured the same way:

    forward return   the card's clean price `h` days after the call against the price on the day of the call
    market           the average forward return of every asset of the same game over the same days
    excess           forward return minus market
    beat             whether it did better than the middle asset of that game over those days

Card returns are lopsided: most assets barely move and a few run a long way. So the market is the equal-weight
average, not the median (against a median, random picks look like winners), and the top and bottom 1% of each
day's returns are capped for the market and the call alike, so one freak print cannot make or break a channel.
With this, a channel that names assets at random scores an excess of zero and beats the middle asset half the time.

A call only counts for a horizon once those `h` days have passed, so nothing here looks ahead. Per channel and
horizon the report gives the number of calls, how often they beat the market, the median and mean excess, and a
t-stat on the mean. The verdict needs at least MIN_CALLS calls and a mean excess of at least MIN_EDGE; below that
it says so instead of guessing.

What this can and cannot say:
- It measures the price after a card is named. It does not know whether the creator said buy, sell or avoid, only
  the tone of the words around it (reported as `tone`). A channel that warns about pumps will "lag" and be right.
- A rise after a video can be the video's own audience buying. A rise that is given back by the longer horizon
  is the pattern to watch for: that is a pump, not a good call.
- Names shared by several printings count for all of them unless the video names the set.

The "fresh" list is assets first named in the last FRESH_DAYS days, with who named them, what the price has done
since, and the asset's own grade and pump label, so a new name can be checked against the evidence.
"""
import numpy as np
import pandas as pd

HORIZONS = (7, 30, 60)
MIN_CALLS = 10
MIN_EDGE = 0.02            # a mean excess smaller than this is not called an edge, however steady it is
FRESH_DAYS = 21


def _num(v, nd=4):
    return None if v is None or v != v else round(float(v), nd)


def _prices(daily):
    """A day-by-asset table of clean prices, carried forward over gaps of up to a week."""
    d = daily[["card_id", "date", "clean_price"]].dropna()
    wide = d.pivot_table(index="date", columns="card_id", values="clean_price", aggfunc="last").sort_index()
    wide.index = pd.to_datetime(wide.index)
    return wide.asfreq("D").ffill(limit=7)


def calls(posts, channels):
    """One row per (channel, asset): the first video of that channel that names the asset."""
    keys = {c["key"]: c for c in channels if c.get("ok", True) and c.get("key")}
    cols = ["channel", "card_id", "date", "tone", "videos", "url", "shared_name"]
    if posts is None or posts.empty or not keys:
        return pd.DataFrame(columns=cols)
    p = posts[(posts["source"] == "youtube") & posts["author"].isin(keys)].copy()
    if p.empty:
        return pd.DataFrame(columns=cols)
    p["channel"] = p["author"].map(lambda k: keys[k]["name"])
    p = p.sort_values(["date", "post_id"])
    g = p.groupby(["channel", "card_id"])
    out = g.agg(date=("date", "first"), tone=("tone", "mean"), videos=("post_id", "nunique"), url=("url", "first"),
                shared_name=("shared_name", "first")).reset_index()
    return out[cols]


def measure(called, daily, cards, horizons=HORIZONS):
    """Add, for each call and horizon, the forward return, the market's, and the excess. Unfinished horizons stay empty."""
    out = called.copy()
    for h in horizons:
        out[f"fwd_{h}"] = np.nan; out[f"mkt_{h}"] = np.nan; out[f"excess_{h}"] = np.nan; out[f"beat_{h}"] = np.nan
    if out.empty or daily is None or daily.empty:
        return out
    wide = _prices(daily)
    game = cards.set_index("card_id")["game"] if "game" in cards.columns else pd.Series(dtype=object)
    by_game = {g: [c for c in ids if c in wide.columns] for g, ids in game.groupby(game).groups.items()}
    last = wide.index.max()
    market = {}
    for i, r in out.iterrows():
        d0 = pd.Timestamp(r["date"])
        if r["card_id"] not in wide.columns or d0 not in wide.index:
            continue
        p0 = wide.at[d0, r["card_id"]]
        if not p0 or p0 != p0:
            continue
        for h in horizons:
            d1 = d0 + pd.Timedelta(days=h)
            if d1 > last:
                continue                                           # not enough days have passed yet
            p1 = wide.at[d1, r["card_id"]]
            if p1 != p1:
                continue
            g = game.get(r["card_id"])
            key = (g, d0, h)
            if key not in market:
                ids = by_game.get(g, [])
                a, b = wide.loc[d0, ids], wide.loc[d1, ids]
                rets = (b / a - 1).replace([np.inf, -np.inf], np.nan).dropna()
                if len(rets) >= 5:
                    lo, hi = rets.quantile(0.01), rets.quantile(0.99)
                    market[key] = (float(rets.clip(lo, hi).mean()), float(rets.median()), float(lo), float(hi))
                else:
                    market[key] = None
            if market[key] is None:
                continue
            avg, mid, lo, hi = market[key]
            fwd = p1 / p0 - 1
            out.at[i, f"fwd_{h}"] = fwd
            out.at[i, f"mkt_{h}"] = avg
            out.at[i, f"excess_{h}"] = min(max(fwd, lo), hi) - avg
            out.at[i, f"beat_{h}"] = 1.0 if fwd > mid else 0.5 if fwd == mid else 0.0      # a tie with the middle asset is half a win
    return out


def _stat(x, beat=None):
    x = pd.Series(x).dropna()
    n = len(x)
    if n == 0:
        return {"calls": 0, "beat_market": None, "median_excess": None, "mean_excess": None, "t": None, "verdict": "no finished calls yet"}
    sd = x.std(ddof=1) if n > 1 else np.nan
    t = x.mean() / (sd / np.sqrt(n)) if sd and sd == sd and sd > 0 else np.nan
    if n < MIN_CALLS:
        verdict = f"too few calls to judge ({n} of {MIN_CALLS})"
    elif t == t and t >= 2 and x.mean() >= MIN_EDGE:
        verdict = "named assets went on to beat their market"
    elif t == t and t <= -2 and x.mean() <= -MIN_EDGE:
        verdict = "named assets went on to lag their market"
    else:
        verdict = "no clear edge either way"
    return {"calls": int(n), "beat_market": _num(pd.Series(beat).dropna().mean() if beat is not None else (x > 0).mean(), 3), "median_excess": _num(x.median()), "mean_excess": _num(x.mean()),
            "t": _num(t, 2), "verdict": verdict}


def track_record(measured, channels, horizons=HORIZONS):
    """Per channel and horizon, how its calls did against the market. Plus one row for every followed channel together."""
    rows = []
    names = [c["name"] for c in channels if c.get("ok", True)]
    info = {c["name"]: c for c in channels}
    for name in names:
        m = measured[measured["channel"] == name]
        rows.append({"channel": name, "title": info[name].get("title"), "url": info[name].get("url"), "game": info[name].get("game"),
                     "picture": info[name].get("picture"), "not_refreshed": bool(info[name].get("stale")),
                     "videos": info[name].get("videos"), "assets_named": int(len(m)),
                     "tone": _num(m["tone"].mean(), 3) if len(m) else None,
                     "horizons": {str(h): _stat(m[f"excess_{h}"], m[f"beat_{h}"]) for h in horizons}})
    both = measured.drop_duplicates(["card_id", "date"]) if len(measured) else measured
    overall = {"channel": "All followed channels", "assets_named": int(measured["card_id"].nunique()) if len(measured) else 0,
               "horizons": {str(h): _stat(both[f"excess_{h}"], both[f"beat_{h}"]) if len(both) else _stat([]) for h in horizons}}
    # a rise at 7 days that is gone by 60 is what a pump looks like
    for r in rows + [overall]:
        a, b = r["horizons"].get("7"), r["horizons"].get("60")
        r["gives_back"] = bool(a and b and a["calls"] >= MIN_CALLS and b["calls"] >= MIN_CALLS
                               and (a["mean_excess"] or 0) > 0.03 and (b["mean_excess"] or 0) < 0)
    return rows, overall


def fresh(called, daily, cards, scores=None, signals=None, record=None, asof=None, days=FRESH_DAYS, limit=60):
    """Assets first named by any followed channel in the last `days` days, newest evidence first."""
    if called.empty:
        return []
    wide = _prices(daily) if daily is not None and len(daily) else None
    asof = pd.Timestamp(asof) if asof else (wide.index.max() if wide is not None else pd.Timestamp(called["date"].max()))
    first = called.groupby("card_id")["date"].min()
    new = first[pd.to_datetime(first) >= asof - pd.Timedelta(days=days)].index
    c = cards.set_index("card_id")
    s = scores.set_index("card_id") if scores is not None and len(scores) else None
    g = signals.set_index("card_id") if signals is not None and len(signals) else None
    good = {r["channel"] for r in (record or []) if any("beat" in (h.get("verdict") or "") for h in r["horizons"].values())}
    out = []
    for cid in new:
        if cid not in c.index:
            continue
        rows = called[called["card_id"] == cid].sort_values("date")
        d0 = pd.Timestamp(rows["date"].iloc[0])
        since = None
        if wide is not None and cid in wide.columns and d0 in wide.index:
            p0, p1 = wide.at[d0, cid], wide[cid].dropna().iloc[-1] if wide[cid].notna().any() else np.nan
            since = p1 / p0 - 1 if p0 and p0 == p0 and p1 == p1 else None
        chans = list(rows["channel"])
        pump = g.at[cid, "pump_label"] if g is not None and cid in g.index else None
        item = {"card_id": cid, "name": c.at[cid, "name"], "game": c.at[cid, "game"], "first_named": d0.strftime("%Y-%m-%d"),
                "channels": chans, "n_channels": len(chans), "proven_channels": [x for x in chans if x in good],
                "tone": _num(rows["tone"].mean(), 3), "videos": int(rows["videos"].sum()), "url": rows["url"].iloc[0],
                "change_since_named": _num(since), "shared_name": bool(rows["shared_name"].any()),
                "overall": _num(s.at[cid, "overall"], 1) if s is not None and cid in s.index else None, "pump_label": pump}
        notes = []
        if pump in ("pumped", "frothy"):
            notes.append(f"price already reads as {pump}")
        if since is not None and since >= 0.25:
            notes.append(f"already up {since:.0%} since it was first named")
        if item["shared_name"]:
            notes.append("name is shared by several printings")
        if len(chans) == 1:
            notes.append("named by one channel only")
        item["notes"] = notes
        out.append(item)
    out.sort(key=lambda x: (-len(x["proven_channels"]), -x["n_channels"], x["pump_label"] in ("pumped", "frothy"), -(x["overall"] or 0)))
    return out[:limit]


def report(posts, daily, cards, channels, scores=None, signals=None, horizons=HORIZONS):
    """Everything the page and the command show."""
    channels = channels or []
    called = calls(posts, channels)
    measured = measure(called, daily, cards, horizons)
    record, overall = track_record(measured, channels, horizons)
    days = int(pd.to_datetime(daily["date"]).nunique()) if daily is not None and len(daily) else 0
    return {"channels": record, "overall": overall, "horizons": list(horizons), "min_calls": MIN_CALLS, "fresh_days": FRESH_DAYS,
            "fresh": fresh(called, daily, cards, scores, signals, record),
            "followed": len([c for c in channels if c.get("ok", True)]),
            "not_found": [{"name": c["name"], "error": c.get("error")} for c in channels if not c.get("ok", True)],
            "calls": int(len(called)), "price_days": days,
            "note": "A call is the first video of a channel that names an asset. Returns are measured against the average asset of "
                    "the same game over the same days, with the most extreme 1% of moves capped. A channel naming assets at random "
                    "would show an excess of zero. This shows what prices did after an asset was named; it is not advice."}
