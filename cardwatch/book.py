"""Supply side: what the listing book and the sales tape say each day.

cost_to_move = dollars needed to buy every listing priced below 1.5x the lowest ask,
i.e. the cost of pushing the lowest asking price up 50%. Low numbers mean a cheap attack.
"""
import numpy as np
import pandas as pd

KEY = ["card_id", "date"]
MOVE_X, NEAR_X, NEW_SELLER_DAYS, CHURN_DAYS, LADDER_RANK = 1.5, 1.1, 30, 14, 5


BOOK_COLS = ["n_listings", "n_sellers", "low_ask", "top_seller_share", "top3_seller_share", "seller_hhi", "cost_to_move",
             "copies_to_move", "near_market_qty", "new_seller_share", "next_copy_premium", "venue_gap", "seller_churn"]


def daily_book(listings, dpos):
    if listings is None or listings.empty:            # price-history-only data: no supply signals
        return pd.DataFrame(columns=KEY + BOOK_COLS)
    l = listings.copy()
    out = l.groupby(KEY).agg(n_listings=("qty", "sum"), n_sellers=("seller_id", "nunique"),
                             low_ask=("price", "min")).reset_index()
    ps = l.groupby(KEY + ["seller_id"])["qty"].sum().reset_index()
    ps["sq"] = ps["qty"] ** 2
    a = ps.groupby(KEY).agg(top=("qty", "max"), tot=("qty", "sum"), sq=("sq", "sum")).reset_index()
    a["top_seller_share"] = a["top"] / a["tot"]
    a["seller_hhi"] = a["sq"] / a["tot"] ** 2
    top3 = (ps.sort_values(KEY + ["qty"], ascending=[True, True, False]).groupby(KEY).head(3)
            .groupby(KEY)["qty"].sum().rename("top3").reset_index())
    a = a.merge(top3, on=KEY)
    a["top3_seller_share"] = a["top3"] / a["tot"]
    out = out.merge(a[KEY + ["top_seller_share", "top3_seller_share", "seller_hhi"]], on=KEY)

    l = l.merge(out[KEY + ["low_ask"]], on=KEY)
    below = l["price"] < MOVE_X * l["low_ask"]
    l["ctm"] = l["price"] * l["qty"] * below
    l["copies"] = l["qty"] * below
    l["nearq"] = l["qty"] * (l["price"] <= NEAR_X * l["low_ask"])
    l["newq"] = l["qty"] * (l["seller_age_days"] < NEW_SELLER_DAYS)
    b = l.groupby(KEY)[["ctm", "copies", "nearq", "newq"]].sum().reset_index()
    out = out.merge(b, on=KEY)
    out["cost_to_move"] = out["ctm"].round(2)
    out["copies_to_move"] = out["copies"]
    out["near_market_qty"] = out["nearq"]
    out["new_seller_share"] = out["newq"] / out["n_listings"]

    # Ladder: how much more the 5th-cheapest copy costs than the cheapest (or the dearest, if under 5).
    l["rk"] = l.groupby(KEY)["price"].rank(method="first")
    ask5 = l[l["rk"] <= LADDER_RANK].groupby(KEY)["price"].max().rename("ask5").reset_index()
    out = out.merge(ask5, on=KEY)
    out["next_copy_premium"] = out["ask5"] / out["low_ask"] - 1

    v = l.groupby(KEY + ["venue"])["price"].min().unstack()
    gap = ((v.max(axis=1) - v.min(axis=1)) / v.min(axis=1)).where(v.notna().sum(axis=1) >= 2)
    out = out.merge(gap.rename("venue_gap").reset_index(), on=KEY, how="left")

    # Seller churn: share of today's sellers who were not listing this card 14 days ago.
    u = ps[KEY + ["seller_id"]].copy()
    u["day"] = u["date"].map(dpos)
    prev = u[["card_id", "day", "seller_id"]].assign(day=lambda x: x["day"] + CHURN_DAYS, seen=1.0)
    m = u.merge(prev, on=["card_id", "day", "seller_id"], how="left")
    ch = m.groupby(KEY).agg(seen=("seen", "sum"), n=("seller_id", "size"), day=("day", "first")).reset_index()
    ch["seller_churn"] = (1 - ch["seen"] / ch["n"]).where(ch["day"] >= CHURN_DAYS)
    out = out.merge(ch[KEY + ["seller_churn"]], on=KEY)
    return out.drop(columns=["ctm", "copies", "nearq", "newq", "ask5"])


def daily_sales(marked):
    s = marked.copy()
    s["settled"] = s["status"] == "settled"
    s["sq"] = s["qty"] * s["settled"]
    s["held"] = s["held_reason"] != ""
    out = s.groupby(KEY).agg(orders=("price", "size"), settled_qty=("sq", "sum"),
                             settled_orders=("settled", "sum"), held_orders=("held", "sum")).reset_index()
    out["cancelled_orders"] = out["orders"] - out["settled_orders"]
    nb = s[s["settled"]].groupby(KEY)["buyer_id"].nunique().rename("n_buyers").reset_index()
    return out.merge(nb, on=KEY, how="left").fillna({"n_buyers": 0})


def add_rip_value(d, cards, contents):
    """rip_value: what a sealed product's contents are worth on average if opened that day.
    = packs inside x sum over the set's singles of (expected copies per pack x that single's clean price)."""
    d = d.copy()
    d["rip_value"] = np.nan
    if cards is None or contents is None or not len(contents):
        return d
    from .score import normalize_cards
    c = normalize_cards(cards)
    sealed = c[(c["product_type"] != "single") & c["packs"].notna()]
    if sealed.empty:
        return d
    member = contents.merge(c[["card_id", "game_key"]], on="card_id")
    member["set_key"] = member["game_key"] + ":" + member["set_code"].astype(str)
    px = d[["card_id", "date", "clean_price"]].merge(member[["card_id", "set_key", "pull_rate"]], on="card_id")
    px["ev"] = px["clean_price"] * px["pull_rate"]
    ev = px.groupby(["set_key", "date"])["ev"].sum(min_count=1).rename("ev_per_pack").reset_index()
    s = sealed.assign(set_key=sealed["game_key"] + ":" + sealed["set_code"])[["card_id", "set_key", "packs"]]
    rv = s.merge(ev, on="set_key")
    rv["rv"] = rv["packs"] * rv["ev_per_pack"]
    d = d.merge(rv[["card_id", "date", "rv"]], on=KEY, how="left")
    d["rip_value"] = d["rv"]
    return d.drop(columns="rv")


def build_daily(tables, prices, marked, dpos):
    """One row per card per day with every signal the scorer and spike detector use."""
    d = prices.merge(daily_book(tables.get("listings"), dpos), on=KEY, how="left")
    for col in BOOK_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.merge(daily_sales(marked), on=KEY, how="left")
    for col in ["orders", "settled_qty", "settled_orders", "cancelled_orders", "held_orders", "n_buyers"]:
        d[col] = d[col].fillna(0)
    for name in ["buylist", "sentiment", "play", "population"]:
        t = tables.get(name)
        if t is None or t.empty:
            continue
        t = t.rename(columns={"price": "buylist"}) if name == "buylist" else t
        d = d.merge(t, on=KEY, how="left")
    si = tables.get("search_interest")
    if si is not None and len(si):
        d = d.merge(si.groupby(KEY)["search_interest"].mean().reset_index(), on=KEY, how="left")
    ss = tables.get("sentiment_sources")
    if ss is not None and len(ss):                    # one column of daily mentions per source, e.g. src_reddit
        wide = ss.pivot_table(index=KEY, columns="source", values="mentions", aggfunc="sum").add_prefix("src_").reset_index()
        d = d.merge(wide, on=KEY, how="left")
        d[[c for c in wide.columns if c.startswith("src_")]] = d[[c for c in wide.columns if c.startswith("src_")]].fillna(0)
    for col in ["buylist", "mentions", "unique_authors", "tone", "manip_mentions", "search_interest", "deck_share", "graded_total"]:
        if col not in d.columns:
            d[col] = np.nan
        d[col] = pd.to_numeric(d[col], errors="coerce")
    q = tables.get("quotes")
    for col in ("market", "mid_ask"):
        d[col] = np.nan
    if q is not None and len(q):                      # price-only sources: the day's quote stands in for the order book
        q = q.groupby(KEY)[["market", "low_ask", "mid_ask"]].last().reset_index().rename(columns={"low_ask": "q_low"})
        d = d.drop(columns=["market", "mid_ask"]).merge(q, on=KEY, how="left")
        for col in ("market", "mid_ask", "q_low"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d["low_ask"] = d["low_ask"].fillna(d["q_low"])
        d = d.drop(columns="q_low")
    d = add_rip_value(d, tables.get("cards"), tables.get("set_contents"))
    d = d.sort_values(KEY).reset_index(drop=True)
    g = d.groupby("card_id", sort=False)
    d["added_listings"] = (d["n_listings"] - g["n_listings"].shift(1) + d["settled_qty"]).clip(lower=0).fillna(0)
    return d
