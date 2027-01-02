"""Does the score mean anything? Score every card as of several past days using only data up to
each day, then look at the 30 days that followed.

For each score band (five equal groups, lowest to highest) this reports:
  median_biggest_swing  typical largest gap between the displayed price and the clean price
  share_with_spike      share of observations followed by any spike
  share_manufactured    share followed by a spike labelled manufactured
A useful score shows all three falling as the score rises. rank_correlation is the Spearman
correlation between score and the size of the swing; more negative is better.
This uses no ground truth, so it runs on real data. Alerts cover suspicious sales that
never became a spike.
"""
import numpy as np
import pandas as pd

HORIZON, BANDS = 30, 5


def validate_score(scored, daily_by, spikes, dates):
    """scored: list of (asof_i, scores as of that day). Observations are pooled across as-of days."""
    rows = []
    for asof_i, sc in scored:
        end = min(asof_i + HORIZON, len(dates) - 1)
        nxt = spikes[(spikes["day_index"] > asof_i) & (spikes["day_index"] <= end)] if len(spikes) else spikes
        any_spike = set(nxt["card_id"]) if len(nxt) else set()
        manuf = set(nxt[nxt["label"] == "manufactured"]["card_id"]) if len(nxt) else set()
        for r in sc.itertuples():
            g = daily_by[r.card_id]
            a = g["clean_price"].to_numpy(float)[asof_i]
            shown = np.fmax(g["naive_price"].to_numpy(float), g["low_ask"].to_numpy(float))[asof_i + 1:end + 1]
            shown = shown[shown == shown]
            swing = float(np.abs(np.log(shown / a)).max()) if a == a and a > 0 and len(shown) else np.nan
            rows.append((r.card_id, asof_i, r.overall, swing, r.card_id in any_spike, r.card_id in manuf))
    df = pd.DataFrame(rows, columns=["card_id", "asof_i", "overall", "swing", "spike", "manufactured"])
    out = {"scored_on": [str(dates[i]) for i, _ in scored], "horizon_days": HORIZON,
           "observations": int(len(df)), "bands": []}
    if len(df) < BANDS * 3:
        out["note"] = "too few observations to band"
        return out
    df["band"] = pd.qcut(df["overall"].rank(method="first"), BANDS, labels=False)
    for b, part in df.groupby("band"):
        out["bands"].append({
            "band": int(b) + 1, "score_range": [float(part["overall"].min()), float(part["overall"].max())],
            "observations": int(len(part)),
            "median_biggest_swing": None if part["swing"].isna().all() else round(float(np.expm1(part["swing"].median())), 3),
            "share_with_spike": round(float(part["spike"].mean()), 3),
            "share_manufactured": round(float(part["manufactured"].mean()), 3)})
    ok = df.dropna(subset=["swing"])
    out["rank_correlation"] = round(float(ok["overall"].rank().corr(ok["swing"].rank())), 3) if len(ok) > 5 else None
    return out


def sale_alerts(marked, daily, min_x=1.5):
    """Suspicious individual sales, whether or not they moved the displayed price.

    A sale is suspicious when it was held out of the clean price (cancelled, or an outlier
    with too few independent buyers) at min_x times the clean price or more.
    """
    cols = ["card_id", "date", "sales", "top_price", "clean_price", "times_clean", "buyers", "cancelled", "reason"]
    h = marked[marked["held_reason"] != ""].merge(daily[["card_id", "date", "clean_price"]], on=["card_id", "date"], how="left")
    h = h[h["price"] >= min_x * h["clean_price"]]
    if h.empty:
        return pd.DataFrame(columns=cols)
    g = h.groupby(["card_id", "date"])
    out = g.agg(sales=("price", "size"), top_price=("price", "max"), clean_price=("clean_price", "first"),
                buyers=("buyer_id", "nunique"), cancelled=("status", lambda s: int((s == "cancelled").sum()))).reset_index()
    out["times_clean"] = (out["top_price"] / out["clean_price"]).round(2)
    out["reason"] = np.where(out["cancelled"] == out["sales"], "high-priced sale(s) cancelled or unpaid",
                             "high-priced sale(s) from too few independent buyers")
    return out[cols].sort_values(["date", "times_clean"], ascending=[False, False]).reset_index(drop=True)
