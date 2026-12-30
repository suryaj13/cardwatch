"""Clean price: a market price that is hard to move with a handful of sales.

Rules, applied day by day using only past data:
  1. Cancelled or unpaid sales never count.
  2. One buyer's purchases of a card on one day count as a single data point.
  3. A sale more than 40% away from the current clean price is held out. Held sales are
     released only once 5+ of them from 4+ different buyers land within 7 days: a price
     is real when independent people keep paying it.
  4. Clean price = median of counted sales over the last 14 days.
  5. Confidence = n / (n + 8), where n is the number of counted data points.
The naive price is what a typical site shows: the mean of the last 10 sales, no checks.
"""
import numpy as np
import pandas as pd

BAND, WINDOW, CONFIRM_DAYS, CONFIRM_N, CONFIRM_BUYERS, NAIVE_N = 1.4, 14, 7, 5, 4, 10
KEY = ["card_id", "date", "buyer_id", "status"]


def price_series(sales, dates):
    """Return (prices per card per day, sales with held_reason / was_held columns)."""
    dpos = {d: i for i, d in enumerate(dates)}
    T = len(dates)
    pts = sales.groupby(KEY, sort=False).agg(price=("price", "median")).reset_index()
    pts["day"] = pts["date"].map(dpos)
    pts["state"] = 0          # 1 counted, 2 cancelled, 3 held
    pts["was_held"] = False
    rows = []
    raw_by_card = {cid: (g["date"].map(dpos).to_numpy(), g["price"].to_numpy(float))
                   for cid, g in sales.groupby("card_id", sort=False)}
    for cid, g in pts.groupby("card_id", sort=False):
        day = g["day"].to_numpy(); price = g["price"].to_numpy(float)
        buyer = g["buyer_id"].to_numpy(object); settled = (g["status"] == "settled").to_numpy()
        state = np.zeros(len(g), int); was_held = np.zeros(len(g), bool)
        rday, rprice = raw_by_card[cid]
        o = np.argsort(rday, kind="stable"); rday, rprice = rday[o], rprice[o]
        ref = np.nan
        for i in range(T):
            new = day == i
            if new.any():
                state[new & ~settled] = 2
                ok = new & settled
                if np.isnan(ref):
                    state[ok] = 1
                else:
                    inband = (price >= ref / BAND) & (price <= ref * BAND)
                    state[ok & inband] = 1
                    state[ok & ~inband] = 3
                    was_held[ok & ~inband] = True
            pend = (state == 3) & (day > i - CONFIRM_DAYS) & (day <= i)
            if pend.sum() >= CONFIRM_N and len(set(buyer[pend])) >= CONFIRM_BUYERS:
                state[pend] = 1
            win = (state == 1) & (day > i - WINDOW) & (day <= i)
            n = int(win.sum())
            clean = float(np.median(price[win])) if n else ref
            ref = clean
            hi = np.searchsorted(rday, i, side="right")
            naive = float(rprice[max(0, hi - NAIVE_N):hi].mean()) if hi else np.nan
            rows.append((cid, dates[i], clean, naive, n, n / (n + 8)))
        pts.loc[g.index, "state"] = state
        pts.loc[g.index, "was_held"] = was_held
    prices = pd.DataFrame(rows, columns=["card_id", "date", "clean_price", "naive_price", "n_counted", "confidence"])
    pts["held_reason"] = pts["state"].map({1: "", 2: "cancelled or unpaid",
                                           3: "outlier: too few independent buyers to confirm"}).fillna("")
    marked = sales.merge(pts[KEY + ["held_reason", "was_held"]], on=KEY, how="left")
    return prices, marked
