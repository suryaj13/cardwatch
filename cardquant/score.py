"""The card score, built for someone deciding which cards are worth holding: four sub-scores a user can take apart, an overall number, a grade and flags.

  hard_to_move     how expensive it is to push this price around
  demand_is_real   how much independent evidence of demand exists
  easy_to_sell     how quickly a copy sells at the market price
  price_is_steady  how calmly the price has behaved
overall = weighted mean of the four, scaled down by upcoming event risk (reprint, ban,
rotation). Every component is 0..1 (1 is good) and is returned with the raw metric behind
it, so the UI can show the working. Components with no data are left out of their
sub-score, never treated as zero.

score_cards can be run as of any past day and then uses only data up to that day. That is
what makes the score testable: see validate.py.
Each card also gets a case: reasons for and risks against, every one tied to a number
(tournament play, chatter and its tone, supply in circulation, reprint and rotation risk,
store buylists, ease of selling, manipulation risk).
The score and case organise evidence. They are not a recommendation to buy or sell.
"""
import json
import numpy as np
import pandas as pd
from .games import ALL_RISK_KINDS, PROFILES, component_weights, game_key

WEIGHTS = {"hard_to_move": 0.30, "demand_is_real": 0.25, "easy_to_sell": 0.20, "price_is_steady": 0.25}
# Weight of each component inside its sub-score.
COMPONENT_W = {
    "hard_to_move": {"cost_to_move": 0.30, "seller_spread": 0.10, "top3_spread": 0.08, "restock_rate": 0.10,
                     "cross_site_agreement": 0.07, "established_sellers": 0.07, "clean_spike_history": 0.07,
                     "ladder_depth": 0.08, "seller_stability": 0.05, "supply_holding": 0.08},
    "demand_is_real": {"play_demand": 0.14, "buylist_support": 0.16, "buyer_spread": 0.10, "broad_chatter": 0.08,
                       "sales_complete": 0.10, "independent_buyers": 0.12, "no_wash_pairs": 0.10,
                       "sales_counted": 0.08, "talk_backed_by_trades": 0.07, "chatter_tone": 0.05},
    "easy_to_sell": {"time_to_sell": 0.22, "sales_depth": 0.15, "price_confidence": 0.13, "sale_cadence": 0.14,
                     "no_dry_spells": 0.10, "price_agreement": 0.10, "ask_near_market": 0.08, "venue_spread": 0.08},
    "price_is_steady": {"low_volatility": 0.30, "small_drawdown": 0.25, "flat_trend": 0.15, "moves_with_set": 0.15,
                        "graded_supply_steady": 0.15},
}
LABELS = {"hard_to_move": "hard to move", "demand_is_real": "real demand", "easy_to_sell": "easy to sell",
          "price_is_steady": "steady price"}
GRADES = [(80, "A", "Very stable"), (65, "B", "Stable"), (50, "C", "Mixed"), (35, "D", "Fragile"), (-1, "F", "Very fragile")]
WINDOW, RISK_DAYS = 30, 90


def _clip(x):
    return float(np.clip(x, 0, 1)) if x is not None and x == x else None


def _num(x, nd=4):
    return None if x is None or x != x or not np.isfinite(x) else round(float(x), nd)


def _mean(parts, weights):
    have = {k: v for k, v in parts.items() if v is not None}
    if not have:
        return None
    w = {k: weights.get(k, 0.1) for k in have}
    return float(sum(have[k] * w[k] for k in have) / sum(w.values()))


def _longest_zero_run(x):
    best = run = 0
    for v in x:
        run = run + 1 if v == 0 else 0
        best = max(best, run)
    return best


def window_stats(marked, asof_i, days=WINDOW):
    """Per-card stats from the sales tape over the trailing window. marked needs a 'day' column."""
    w = marked[(marked["day"] > asof_i - days) & (marked["day"] <= asof_i)]
    st = w[w["status"] == "settled"]
    out = pd.DataFrame(index=pd.Index(w["card_id"].unique(), name="card_id"))
    if w.empty:
        return out
    vc = st.groupby(["card_id", "venue"]).size()
    out["venue_top_share"] = vc.groupby("card_id").max() / vc.groupby("card_id").sum()
    bq = st.groupby(["card_id", "buyer_id"]).agg(qty=("qty", "sum"), n=("qty", "size"))
    tot = bq.groupby("card_id")["qty"].sum()
    out["repeat_buyer_share"] = (bq[bq["n"] >= 2].groupby("card_id")["qty"].sum() / tot).reindex(tot.index).fillna(0)
    if "seller_id" in st.columns and st["seller_id"].notna().any():
        pc = st.dropna(subset=["seller_id"]).groupby(["card_id", "buyer_id", "seller_id"]).size()
        ptot = pc.groupby("card_id").sum()
        out["pair_repeat_share"] = (pc[pc >= 2].groupby("card_id").sum() / ptot).reindex(ptot.index).fillna(0)
    ct = st[st["held_reason"] == ""]
    if len(ct):
        q = ct.groupby("card_id")["price"].quantile([0.25, 0.5, 0.75]).unstack()
        out["price_dispersion"] = (q[0.75] - q[0.25]) / q[0.5]
    out["held_rate"] = (w["held_reason"] != "").groupby(w["card_id"]).mean()
    return out


def score_cards(daily_by, spikes, calendar, dates, marked, cards, asof_i=None, weights=None):
    """daily_by: {card_id: daily rows sorted by date}. Returns one row per card as of dates[asof_i].

    weights: optional {game_key: {sub_score: {component: weight}}} from tune.py, replacing the
    hand-set weights for those games."""
    asof_i = len(dates) - 1 if asof_i is None else asof_i
    asof = str(dates[asof_i]); asof_ts = pd.Timestamp(asof)
    past = spikes[(spikes["label"] == "manufactured") & (spikes["day_index"] <= asof_i)] if len(spikes) else spikes
    n_manuf = past.groupby("card_id").size().to_dict() if len(past) else {}
    cal = calendar[calendar["kind"].isin(ALL_RISK_KINDS)] if len(calendar) else calendar
    cards = normalize_cards(cards)
    attr = cards.set_index("card_id")
    key_of = attr["game_key"].to_dict()
    cw_by = {k: component_weights(COMPONENT_W, k) for k in PROFILES}
    if weights:
        cw_by.update({k: v for k, v in weights.items() if k in cw_by})
    cal_by = dict(tuple(cal.groupby("card_id"))) if len(cal) else {}
    win = window_stats(marked, asof_i)

    # 30-day return per card, then each card's move relative to the median of its set.
    ret30 = {}
    for cid, g in daily_by.items():
        p = g["clean_price"].to_numpy(float)[:asof_i + 1]
        a, b = (p[-1], p[-1 - WINDOW]) if len(p) > WINDOW else (np.nan, np.nan)
        ret30[cid] = np.log(a / b) if a == a and b == b and a > 0 and b > 0 else np.nan
    set_of = {r.card_id: (r.game_key, r.set_code) for r in cards.itertuples() if r.set_code}
    by_set = {}
    for cid, r in ret30.items():
        if r == r and cid in set_of:
            by_set.setdefault(set_of[cid], []).append(r)
    set_med = {k: float(np.median(v)) for k, v in by_set.items() if len(v) >= 3}

    rows = []
    for cid, full in daily_by.items():
        g = full.iloc[:asof_i + 1]
        w = g.tail(WINDOW); x = g.iloc[-1]
        gk = key_of.get(cid, "default"); prof = PROFILES[gk]
        reprintable = bool(attr.at[cid, "reprintable"]) if cid in attr.index else True
        print_run = attr.at[cid, "print_run"] if cid in attr.index and attr.at[cid, "print_run"] == attr.at[cid, "print_run"] else None
        ptype = attr.at[cid, "product_type"] if cid in attr.index else "single"
        is_sealed = ptype != "single"
        in_print = attr.at[cid, "in_print"] if cid in attr.index and attr.at[cid, "in_print"] == attr.at[cid, "in_print"] else None
        ws = win.loc[cid] if cid in win.index else pd.Series(dtype=float)
        get = lambda k: float(ws[k]) if k in ws.index and ws[k] == ws[k] else None
        sold = w["settled_qty"].sum(); orders = w["orders"].sum()
        mentions = w["mentions"].sum(min_count=1)
        clean = x["clean_price"] if x["clean_price"] == x["clean_price"] and x["clean_price"] > 0 else None
        restock = w["added_listings"].sum() / max(sold, 1)
        has_book = x["n_listings"] == x["n_listings"]
        days_to_sell = (x["near_market_qty"] / max(sold / len(w), 1e-9) if sold > 0 else np.inf) if has_book else np.nan
        spikes_n = int(n_manuf.get(cid, 0))

        n7 = g["n_listings"].tail(7).mean()
        n_then = g["n_listings"].iloc[-37:-30].mean() if len(g) >= 37 else np.nan
        supply_trend = n7 / n_then - 1 if n_then == n_then and n_then > 0 else np.nan
        talk_to_trade = mentions / max(sold, 1) if mentions == mentions else None
        m_w = w["mentions"].fillna(0)
        tone = float((w["tone"] * m_w).sum() / m_w.sum()) if w["tone"].notna().any() and m_w.sum() > 0 else None
        cadence = float((w["settled_qty"] > 0).mean())
        dry = _longest_zero_run(g["settled_qty"].tail(60).to_numpy())
        ask_gap = x["low_ask"] / clean - 1 if clean else None
        p60 = g["clean_price"].tail(61).to_numpy(float)
        lr = np.diff(np.log(p60[p60 == p60])) if (p60 == p60).sum() > 5 else np.array([])
        vol = float(lr.std()) if len(lr) else None
        p90 = g["clean_price"].tail(90).to_numpy(float); p90 = p90[p90 == p90]
        drawdown = float((1 - p90 / np.maximum.accumulate(p90)).max()) if len(p90) > 5 else None
        r30 = ret30[cid]
        idio = r30 - set_med[set_of[cid]] if r30 == r30 and cid in set_of and set_of[cid] in set_med else None
        pop = g["graded_total"].tail(90).dropna()
        pop_growth = float(pop.iloc[-1] / pop.iloc[0] - 1) if len(pop) > 14 and pop.iloc[0] > 0 else None

        hard = {
            "cost_to_move": _clip((np.log10(x["cost_to_move"] + 1) - 1.5) / 2.8),
            "seller_spread": _clip(1 - x["top_seller_share"]),
            "top3_spread": _clip(1 - (x["top3_seller_share"] - 0.3) / 0.6),
            "restock_rate": _clip(restock / 1.5),
            "cross_site_agreement": _clip(1 - x["venue_gap"] / 0.3),
            "established_sellers": _clip(1 - x["new_seller_share"] / 0.4),
            "clean_spike_history": _clip(1 - spikes_n / 2),
            "ladder_depth": _clip(1 - x["next_copy_premium"] / 0.5),
            "seller_stability": _clip(1 - x["seller_churn"] / 0.6),
            "supply_holding": _clip(1 + supply_trend / 0.5),
        }
        demand = {
            "play_demand": _clip(x["deck_share"] / 0.15),
            "buylist_support": _clip((x["buylist"] / clean - 0.3) / 0.35) if clean else None,
            "buyer_spread": _clip(w["n_buyers"].sum() / max(w["settled_orders"].sum(), 1)) if sold > 0 else None,
            "broad_chatter": _clip(w["unique_authors"].sum() / mentions * min(1, np.log10(mentions + 1) / 2))
            if mentions and mentions > 0 else None,
            "sales_complete": _clip((w["settled_orders"].sum() / orders - 0.8) / 0.2) if orders > 0 else None,
            "independent_buyers": _clip(1 - get("repeat_buyer_share") / 0.5) if get("repeat_buyer_share") is not None else None,
            "no_wash_pairs": _clip(1 - get("pair_repeat_share") / 0.3) if get("pair_repeat_share") is not None else None,
            "sales_counted": _clip(1 - get("held_rate") / 0.3) if get("held_rate") is not None else None,
            "talk_backed_by_trades": _clip(1 - (talk_to_trade - 3) / 12) if talk_to_trade is not None else None,
            "chatter_tone": _clip((tone + 1) / 2) if tone is not None else None,
        }
        sell = {
            "time_to_sell": (_clip(1 - np.log(max(days_to_sell, 1)) / np.log(120)) if np.isfinite(days_to_sell) else 0.0) if has_book else None,
            "sales_depth": _clip(orders / prof["sales_depth_target"]),
            "price_confidence": _clip(x["confidence"]),
            "sale_cadence": _clip(cadence / prof["cadence_target"]),
            "no_dry_spells": _clip(1 - dry / prof["dry_scale"]),
            "price_agreement": _clip(1 - get("price_dispersion") / 0.4) if get("price_dispersion") is not None else None,
            "ask_near_market": _clip(1 - abs(ask_gap) / 0.3) if ask_gap is not None else None,
            "venue_spread": _clip(1 - (get("venue_top_share") - 0.5) / 0.5) if get("venue_top_share") is not None else None,
        }
        steady = {
            "low_volatility": _clip(1 - vol / 0.04) if vol is not None else None,
            "small_drawdown": _clip(1 - drawdown / 0.5) if drawdown is not None else None,
            "flat_trend": _clip(1 - abs(r30) / 0.5) if r30 == r30 else None,
            "moves_with_set": _clip(1 - abs(idio) / 0.4) if idio is not None else None,
            "graded_supply_steady": _clip(1 - pop_growth / 0.3) if pop_growth is not None else None,
        }
        if is_sealed:
            demand["play_demand"] = None            # nobody plays a sealed box; its demand shows up in the other signals
        po = "price_only" in g.columns and bool(x["price_only"])
        moved30 = still = mid_gap = ask_usual = mid_usual = None
        if po:
            # Prices only. Nothing here knows who bought or who is selling, so those components carry no value.
            # How often the quoted price changes stands in, roughly, for how often the card trades.
            mk = g["market"].to_numpy(float)
            same = ~(np.abs(np.diff(mk)) > 1e-9)
            moved30 = int((~same[-WINDOW:]).sum()) if len(same) else 0
            still = _longest_zero_run((~same[-60:]).astype(float)) if len(same) else 0
            # the typical listing against today's market price (not the fair price, which lags on purpose)
            mid_gap = x["mid_ask"] / mk[-1] - 1 if mk[-1] == mk[-1] and mk[-1] > 0 and x["mid_ask"] == x["mid_ask"] and x["mid_ask"] > 0 else None
            # Where this asset's listings usually sit against its price. On thin assets the cheapest listing is
            # always far above the last sale, so a gap only means something when it is wider than the asset's own normal.
            past = g.iloc[-67:-7] if len(g) >= 21 else g.iloc[:0]
            with np.errstate(divide="ignore", invalid="ignore"):
                a = (past["low_ask"] / past["clean_price"] - 1).replace([np.inf, -np.inf], np.nan).dropna()
                b = (past["mid_ask"] / past["market"] - 1).replace([np.inf, -np.inf], np.nan).dropna()
            ask_usual = float(a.median()) if len(a) >= 10 else None
            mid_usual = float(b.median()) if len(b) >= 10 else None
            hard = {k: None for k in hard}
            for k in ("buyer_spread", "sales_complete", "independent_buyers", "no_wash_pairs", "sales_counted", "talk_backed_by_trades"):
                demand[k] = None
            for k in ("time_to_sell", "sales_depth", "price_confidence", "price_agreement", "ask_near_market", "venue_spread"):
                sell[k] = None
            sell["sale_cadence"] = _clip(moved30 / 15)
            sell["no_dry_spells"] = _clip(1 - still / 30)
        recent = (g["market"] if po else g["clean_price"]).tail(WINDOW).to_numpy(float)
        recent = recent[recent == recent]
        off_high = float(1 - recent[-1] / recent.max()) if len(recent) > 5 and recent.max() > 0 else None
        comps = {"hard_to_move": hard, "demand_is_real": demand, "easy_to_sell": sell, "price_is_steady": steady}
        subs = {k: _mean(v, cw_by[gk][k]) for k, v in comps.items()}
        have = {k: v for k, v in subs.items() if v is not None}
        base = sum(WEIGHTS[k] * v for k, v in have.items()) / sum(WEIGHTS[k] for k in have) if have else 0.0

        risk, events = 0.0, []
        if cid in cal_by:
            for e in cal_by[cid].itertuples():
                dd = (pd.Timestamp(e.date) - asof_ts).days
                if e.kind not in prof["severity"] or (e.kind == "reprint" and not reprintable):
                    continue
                if 0 <= dd <= RISK_DAYS:
                    risk = max(risk, float(e.probability) * prof["severity"][e.kind])
                    events.append(f"{e.kind.replace('_', ' ')} risk in {dd} days ({float(e.probability):.0%} likely): {e.note}")
        n_comp = sum(v is not None for c in comps.values() for v in c.values())
        coverage = n_comp / sum(len(c) for c in comps.values())
        score_conf = round(min(1.0, len(g) / 90) * (0.5 + 0.5 * float(x["confidence"])) * (0.5 + 0.5 * coverage), 2)

        flags = list(events)
        if x["top_seller_share"] >= 0.4:
            flags.append(f"one seller holds {x['top_seller_share']:.0%} of listings")
        if x["cost_to_move"] < 250:
            flags.append(f"${x['cost_to_move']:,.0f} buys every copy within 50% of the lowest ask")
        if x["new_seller_share"] >= 0.3:
            flags.append(f"{x['new_seller_share']:.0%} of listings are from accounts under 30 days old")
        if x["venue_gap"] == x["venue_gap"] and x["venue_gap"] >= 0.3:
            flags.append(f"sites disagree on the lowest price by {x['venue_gap']:.0%}")
        if clean and x["naive_price"] == x["naive_price"] and x["naive_price"] >= 1.3 * clean:
            flags.append(f"recent sales average ${x['naive_price']:,.2f} but the clean price is ${clean:,.2f}")
        if ask_gap is not None and ask_gap >= 0.3:
            flags.append(f"the cheapest listing is {ask_gap:.0%} above the clean price")
        if x["next_copy_premium"] >= 0.5:
            flags.append(f"the 5th-cheapest copy costs {x['next_copy_premium']:.0%} more than the cheapest")
        if supply_trend == supply_trend and supply_trend <= -0.3:
            flags.append(f"listings are down {-supply_trend:.0%} in 30 days")
        if (get("pair_repeat_share") or 0) >= 0.15:
            flags.append(f"{get('pair_repeat_share'):.0%} of sales are the same buyer and seller trading repeatedly")
        if (get("repeat_buyer_share") or 0) >= 0.4:
            flags.append(f"repeat buyers took {get('repeat_buyer_share'):.0%} of copies sold this month")
        if (get("held_rate") or 0) >= 0.2:
            flags.append(f"{get('held_rate'):.0%} of this month's sales were cancelled or held out as outliers")
        if talk_to_trade is not None and talk_to_trade >= 10 and mentions >= 30:
            flags.append(f"{talk_to_trade:.0f} posts for every copy sold: more talk than trade")
        if vol is not None and vol >= 0.04:
            flags.append(f"price swings about {vol:.0%} a day")
        if drawdown is not None and drawdown >= 0.3:
            flags.append(f"fell {drawdown:.0%} from its 90-day high at one point")
        if pop_growth is not None and pop_growth >= 0.2:
            flags.append(f"graded copies grew {pop_growth:.0%} in 90 days")
        if np.isfinite(days_to_sell) and days_to_sell >= 60:
            flags.append(f"about {days_to_sell:.0f} days of supply at the market price")
        if dry >= prof["dry_scale"] * 14 / 30 and not po:
            flags.append(f"went {dry} days without a sale in the last 60")
        if spikes_n:
            flags.append(f"{spikes_n} manufactured-looking spike(s) on record")
        if x["n_counted"] < 3 and not po:
            flags.append(f"price rests on {int(x['n_counted'])} recent sale(s)")
        if po:
            if moved30 <= 3:
                flags.append(f"the market price moved on only {moved30} of the last 30 days: it rarely trades")
            if mid_gap is not None and mid_gap >= 0.4:
                flags.append(f"the typical listing asks {mid_gap:.0%} more than it has been selling for")
        elif not has_book:
            flags.append("no listing data: supply and manipulation checks are not available for this card")

        prev = g.iloc[-2 * WINDOW:-WINDOW]
        m_prev = prev["mentions"].sum(min_count=1) if len(prev) == WINDOW else np.nan
        mention_trend = mentions / m_prev - 1 if mentions == mentions and m_prev == m_prev and m_prev > 0 else None
        ds_then = g["deck_share"].iloc[-1 - WINDOW] if len(g) > WINDOW else np.nan
        play_change = x["deck_share"] - ds_then if x["deck_share"] == x["deck_share"] and ds_then == ds_then else None
        breadth = w["unique_authors"].sum() / mentions if mentions and mentions > 0 else None
        graded = x["graded_total"] if x["graded_total"] == x["graded_total"] else None
        b2p = x["buylist"] / clean if clean and x["buylist"] == x["buylist"] else None
        bl_then = g["buylist"].iloc[-1 - WINDOW] if len(g) > WINDOW else np.nan
        buylist_change = x["buylist"] / bl_then - 1 if bl_then == bl_then and bl_then > 0 and x["buylist"] == x["buylist"] else None

        src_cols = [c for c in g.columns if c.startswith("src_")]
        active, rising = [], []
        for c in src_cols:
            now_, then_ = w[c].sum(), (prev[c].sum() if len(prev) == WINDOW else np.nan)
            if now_ >= 3:
                active.append(c[4:])
                if then_ == then_ and now_ >= 5 and now_ >= 1.3 * max(then_, 1):
                    rising.append(c[4:])
        s_now = g["search_interest"].tail(14).mean()
        s_then = g["search_interest"].iloc[-44:-14].mean() if len(g) >= 44 else np.nan
        search_trend = s_now / s_then - 1 if s_then == s_then and s_then > 0 and s_now == s_now else None
        manip_talk = w["manip_mentions"].sum(min_count=1)
        manip_talk = int(manip_talk) if manip_talk == manip_talk else None

        # The investment case: reasons a buyer could give, and the risks, each tied to a number.
        pro, con = [], list(flags)
        if po:
            con.append("prices only: this source has no individual sales or listings, so buyer and seller checks are not available")
        if len(rising) >= 2:
            pro.append(f"chatter is rising on {len(rising)} separate sources ({', '.join(sorted(rising))})")
        elif len(active) >= 3 and len(rising) == 1 and mention_trend is not None and mention_trend >= 0.5:
            con.append(f"chatter is rising on {rising[0]} only, not on the other {len(active) - 1} sources")
        if search_trend is not None and search_trend >= 0.3:
            pro.append(f"search interest is up {search_trend:.0%}")
        elif search_trend is not None and search_trend <= -0.3:
            con.append(f"search interest is down {-search_trend:.0%}")
        if manip_talk and manip_talk >= 3:
            con.append(f"{manip_talk} posts this month call it a buyout, pump or manipulation")
        rip = x["rip_value"] if "rip_value" in g.columns and x["rip_value"] == x["rip_value"] and x["rip_value"] > 0 else None
        premium = clean / rip - 1 if rip and clean else None
        rip_then = g["rip_value"].iloc[-1 - WINDOW] if rip and len(g) > WINDOW else np.nan
        clean_then = g["clean_price"].iloc[-1 - WINDOW] if len(g) > WINDOW else np.nan
        premium_change = (premium - (clean_then / rip_then - 1)) if premium is not None and rip_then == rip_then and rip_then > 0 and clean_then == clean_then else None
        if is_sealed:
            if premium is not None:
                if premium <= -0.10:
                    pro.append(f"sealed for ${clean:,.2f}, but the contents average ${rip:,.2f} opened: {-premium:.0%} below rip value")
                elif premium >= 1.0:
                    con.append(f"priced at {premium + 1:.1f}x what the contents average opened (${rip:,.2f}): all the value is in it staying sealed")
                else:
                    pro.append(f"contents average ${rip:,.2f} opened, so the sealed premium is a modest {premium:+.0%}")
                if premium_change is not None and premium_change >= 0.15:
                    con.append(f"the sealed premium widened {premium_change * 100:.0f} points in 30 days without the contents rising to match")
            if in_print == 0:
                pro.append("out of print: no new sealed supply is being made")
            elif in_print == 1:
                con.append("still in print: more sealed supply can arrive at retail price")
        if x["deck_share"] == x["deck_share"] and not is_sealed:
            if x["deck_share"] >= 0.05:
                up = f", up {play_change * 100:.0f} points in 30 days" if play_change and play_change >= 0.02 else ""
                pro.append(prof["play_pro"].format(x=x["deck_share"]) + up)
            elif x["deck_share"] < 0.005:
                con.append(prof["play_none"])
            if play_change is not None and play_change <= -0.03:
                con.append(prof["play_down"].format(x=-play_change * 100))
        if mention_trend is not None and mentions >= 20:
            if mention_trend >= 0.5 and breadth is not None and breadth >= 0.6:
                pro.append(f"online chatter is up {mention_trend:.0%} in 30 days, from many separate accounts")
            elif mention_trend >= 0.5 and breadth is not None and breadth < 0.35:
                con.append(f"chatter is up {mention_trend:.0%} but mostly from a few repeat accounts")
            elif mention_trend <= -0.4:
                con.append(f"online chatter is down {-mention_trend:.0%} in 30 days")
        if tone is not None and mentions and mentions >= 20:
            if tone >= 0.3:
                pro.append("talk about the card is mostly positive")
            elif tone <= -0.2:
                con.append("talk about the card is mostly negative")
        if b2p is not None and b2p >= 0.55:
            pro.append(f"stores pay {b2p:.0%} of the price in cash, so they expect it to hold")
        elif b2p is not None and b2p < 0.4:
            con.append(f"stores pay only {b2p:.0%} of the price in cash")
        if supply_trend == supply_trend and supply_trend <= -0.15 and (get("repeat_buyer_share") or 0) < 0.3:
            pro.append(f"listings are down {-supply_trend:.0%} in 30 days with buying spread across many people")
        if graded is not None and pop_growth is not None and pop_growth <= 0.05:
            pro.append(f"graded supply is nearly fixed: {graded:,.0f} copies, up {max(pop_growth, 0):.0%} in 90 days")
        if not events:
            pro.append(prof["no_event"])
        if not reprintable and "reprint" in prof["severity"]:
            pro.append("can never be reprinted")
        if print_run:
            pro.append(f"serial numbered: only {int(print_run):,} copies exist")
        if np.isfinite(days_to_sell) and days_to_sell <= 14 and dry < prof["dry_scale"] * 14 / 30:
            pro.append(f"sells quickly: about {days_to_sell:.0f} days of supply at the market price")
        if x["cost_to_move"] >= 2000:
            pro.append(f"hard to manipulate: ${x['cost_to_move']:,.0f} to push the lowest ask up 50%")
        if po and moved30 >= 20:
            pro.append(f"trades often: the market price moved on {moved30} of the last 30 days")
        if vol is not None and drawdown is not None and vol <= 0.012 and drawdown <= 0.1:
            pro.append(f"calm price: worst dip from its 90-day high was {drawdown:.0%}")
        if r30 == r30 and idio is not None and idio >= 0.1 and (get("repeat_buyer_share") or 0) < 0.3:
            pro.append(f"up {np.expm1(r30):.0%} in 30 days, ahead of its set, on the clean price")

        metrics = {
            "cost_to_move_usd": _num(x["cost_to_move"], 2), "copies_to_move": _num(x["copies_to_move"], 0),
            "top_seller_share": _num(x["top_seller_share"]), "top3_seller_share": _num(x["top3_seller_share"]),
            "restock_rate": _num(restock), "venue_gap": _num(x["venue_gap"]),
            "new_seller_share": _num(x["new_seller_share"]), "manufactured_spikes": spikes_n,
            "next_copy_premium": _num(x["next_copy_premium"]), "seller_churn_14d": _num(x["seller_churn"]),
            "supply_trend_30d": _num(supply_trend), "deck_share": _num(x["deck_share"]),
            "buylist_to_price": _num(x["buylist"] / clean) if clean else None,
            "repeat_buyer_share": _num(get("repeat_buyer_share")), "pair_repeat_share": _num(get("pair_repeat_share")),
            "held_sale_rate": _num(get("held_rate")), "talk_to_trade": _num(talk_to_trade, 2), "chatter_tone": _num(tone),
            "days_to_sell": _num(days_to_sell, 1), "orders_30d": _num(orders, 0), "sale_day_share": _num(cadence),
            "longest_dry_spell_days": dry, "price_dispersion": _num(get("price_dispersion")),
            "ask_vs_clean": _num(ask_gap), "venue_top_share": _num(get("venue_top_share")),
            "daily_volatility": _num(vol), "max_drawdown_90d": _num(drawdown), "return_30d": _num(r30),
            "return_vs_set": _num(idio), "graded_growth_90d": _num(pop_growth),
            "graded_total": _num(graded, 0), "mention_trend_30d": _num(mention_trend), "mentions_30d": _num(mentions, 0),
            "chatter_breadth": _num(breadth), "deck_share_change_30d": _num(play_change),
            "print_run": _num(print_run, 0), "reprintable": reprintable, "buylist_change_30d": _num(buylist_change),
            "sources_active": active, "sources_rising": rising, "search_trend": _num(search_trend),
            "product_type": ptype, "rip_value": _num(rip, 2), "sealed_premium": _num(premium),
            "sealed_premium_change_30d": _num(premium_change), "in_print": None if in_print is None else bool(in_print),
            "manipulation_talk_30d": manip_talk, "price_only": po, "price_moved_days_30d": moved30,
            "longest_unchanged_days": still, "typical_listing_vs_fair": _num(mid_gap), "ask_gap_usual": _num(ask_usual), "listing_gap_usual": _num(mid_usual),
            "market_today": _num(x["market"], 2) if po and x["market"] == x["market"] else None,
            "off_30d_high": _num(off_high),
            "lowest_listing": _num(x["low_ask"], 2) if x["low_ask"] == x["low_ask"] else None,
        }
        rows.append({
            "card_id": cid, "asof": asof, "overall": round(100 * base * (1 - risk), 1),
            **{k: None if v is None else round(100 * v, 1) for k, v in subs.items()},
            "event_risk": round(risk, 2), "score_confidence": score_conf,
            "clean_price": _num(clean, 2), "naive_price": _num(x["naive_price"], 2),
            "price_confidence": round(float(x["confidence"]), 2),
            "cost_to_move": _num(x["cost_to_move"], 2), "copies_to_move": _num(x["copies_to_move"], 0),
            "n_listings": _num(x["n_listings"], 0), "n_sellers": _num(x["n_sellers"], 0),
            "days_to_sell": _num(days_to_sell, 1),
            "components": json.dumps(comps), "metrics": json.dumps(metrics), "flags": json.dumps(flags),
            "case": json.dumps({"for": pro, "against": con}),
            "reasons_for": len(pro), "reasons_against": len(con),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Percentile is within the card's own game, so a Pokémon card is ranked against Pokémon cards.
    out["percentile"] = (out.groupby(out["card_id"].map(key_of).fillna("default"))["overall"].rank(pct=True) * 100).round(0).astype(int)
    grade, word = [], []
    for v in out["overall"]:
        _, g_, w_ = next(t for t in GRADES if v >= t[0])
        grade.append(g_); word.append(w_)
    out["grade"], verdicts = grade, []
    for r, wd in zip(out.itertuples(), word):
        subs = {k: getattr(r, k) for k in WEIGHTS if getattr(r, k) is not None and getattr(r, k) == getattr(r, k)}
        if not subs:
            verdicts.append(f"{wd}. Not enough data to say why."); continue
        best, worst = max(subs, key=subs.get), min(subs, key=subs.get)
        fl = json.loads(r.flags)
        tail = f" Watch: {fl[0]}." if fl else ""
        verdicts.append(f"{wd}. Strongest on {LABELS[best]} ({subs[best]:.0f}), weakest on {LABELS[worst]} ({subs[worst]:.0f}).{tail}")
    out["verdict"] = verdicts
    return out


# One plain line per component, for tooltips and the methodology page.
DESCRIPTIONS = {
    "cost_to_move": "Dollars needed to buy every listing within 50% of the lowest ask.",
    "seller_spread": "How little of the supply the largest seller holds.",
    "top3_spread": "How little of the supply the three largest sellers hold together.",
    "restock_rate": "How quickly new listings replace copies that sell.",
    "cross_site_agreement": "How closely marketplaces agree on the lowest price.",
    "established_sellers": "Share of listings from accounts older than 30 days.",
    "clean_spike_history": "Fewer past spikes labelled manufactured.",
    "ladder_depth": "How little extra the 5th-cheapest copy costs over the cheapest.",
    "seller_stability": "How many of today's sellers were already listing two weeks ago.",
    "supply_holding": "Whether the number of listings is holding up over 30 days.",
    "play_demand": "How often the card appears in winning tournament decks.",
    "buylist_support": "How much stores will pay in cash, relative to the price.",
    "buyer_spread": "How many different buyers stand behind recent sales.",
    "broad_chatter": "Whether online talk comes from many separate accounts.",
    "sales_complete": "Share of orders that were paid and completed.",
    "independent_buyers": "How little of the volume went to repeat buyers.",
    "no_wash_pairs": "How rarely the same buyer and seller trade the card repeatedly.",
    "sales_counted": "Share of sales that passed the clean-price checks.",
    "talk_backed_by_trades": "Whether the amount of talk is matched by actual sales.",
    "chatter_tone": "Whether online talk about the card is positive.",
    "time_to_sell": "How quickly the copies listed at the market price would sell.",
    "sales_depth": "Number of orders in the past 30 days.",
    "price_confidence": "How many counted sales the clean price rests on.",
    "sale_cadence": "Share of the past 30 days with at least one sale.",
    "no_dry_spells": "How short the longest stretch without a sale was in 60 days.",
    "price_agreement": "How tightly recent sale prices cluster.",
    "ask_near_market": "How close the cheapest listing is to the clean price.",
    "venue_spread": "Whether sales are spread across marketplaces.",
    "low_volatility": "How small the day-to-day price swings are.",
    "small_drawdown": "How shallow the worst fall from a 90-day high was.",
    "flat_trend": "How little the price moved over 30 days, in either direction.",
    "moves_with_set": "Whether the card moved in line with the rest of its set.",
    "graded_supply_steady": "Whether the number of graded copies is growing slowly.",
}


def normalize_cards(cards):
    """Fill optional card columns and add game_key so every later step can rely on them."""
    c = cards.copy()
    for col, default in (("game", ""), ("set_code", ""), ("rarity", ""), ("subject", ""), ("variant", ""),
                         ("reprintable", 1), ("print_run", np.nan), ("rookie", 0), ("product_type", "single"),
                         ("packs", np.nan), ("in_print", np.nan), ("official_url", ""), ("listing_url", ""), ("image_url", ""), ("tcgplayer_id", ""), ("scryfall_id", "")):
        if col not in c.columns:
            c[col] = default
    for col in ("game", "set_code", "rarity", "subject", "variant"):
        c[col] = c[col].fillna("").astype(str)
    c["reprintable"] = pd.to_numeric(c["reprintable"], errors="coerce").fillna(1).astype(int)
    c["rookie"] = pd.to_numeric(c["rookie"], errors="coerce").fillna(0).astype(int)
    c["print_run"] = pd.to_numeric(c["print_run"], errors="coerce")
    c["packs"] = pd.to_numeric(c["packs"], errors="coerce")
    c["in_print"] = pd.to_numeric(c["in_print"], errors="coerce")
    c["product_type"] = c["product_type"].fillna("single").astype(str).str.lower().str.strip().replace({"": "single"})
    c.loc[(c["product_type"] == "pack") & c["packs"].isna(), "packs"] = 1
    c["game_key"] = c["game"].map(game_key)
    return c


def methodology():
    from .games import describe
    return {"games": describe(), "sub_score_weights": WEIGHTS, "sub_score_labels": LABELS,
            "components": {sub: [{"key": k, "weight": w, "description": DESCRIPTIONS[k]} for k, w in comp.items()]
                           for sub, comp in COMPONENT_W.items()},
            "event_risk_severity": {k: p["severity"] for k, p in PROFILES.items() if k != "default"},
            "grades": [{"grade": g, "min_score": max(m, 0), "meaning": w} for m, g, w in GRADES],
            "note": "Describes price risk. Not a recommendation to buy or sell."}
