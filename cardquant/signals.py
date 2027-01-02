"""Three layers, in order. A card has to pass each one before the next is asked.

1. PUMP SCORE (0-100): is this price being pushed? The "meme coin" check.
     pumped >= 60, frothy 35-59, clean < 35. Built from manufactured-looking spikes, a displayed
     price above what independent sales support, suspicious sales, the same accounts trading
     back and forth, new or concentrated sellers, and a run-up with nothing behind it.

2. QUALITY: the 33-component score and case from score.py (sentiment, play, supply, risk...).

3. SETUPS: reasons demand may be about to outrun supply while the price hasn't moved.
     play_before_price   use/tournament share rising, price still flat
     supply_drain        listings falling for a month, buying spread across many people, price flat
     stores_lead         store buylist rising faster than the market price
     confirmed_breakout  a recent spike the detector labelled organic, confirmed by the clean price
     fixed_supply        can't be reprinted or serial numbered, with chatter broadening
     below_rip_value     a sealed pack or box priced under what its contents average when opened
   A setup only becomes a "would buy" if the card passes every filter: not pumped, some real
   trading activity, no near-term event risk, decent quality.

Cards are treated as assets valued at their clean price. How someone actually buys or sells
(in person, at a show, from another collector, through a vendor) is up to them, so no
marketplace fee is assumed here. fair_price is the clean price; lowest_ask is shown for reference.

Setups are hypotheses. trades.py tests each one on history after costs, and a setup that has
not earned its keep is shown as unproven or not working. None of this is advice to buy or sell.
"""
import json
import pandas as pd
from .games import PROFILES
from .score import normalize_cards

PUMPED, FROTHY = 60, 35
SPIKE_DAYS, ALERT_DAYS, BREAKOUT_DAYS = 30, 14, 10
MIN_PRICE, MAX_EVENT_RISK, MIN_QUALITY, MAX_DAYS_TO_SELL = 2.0, 0.15, 55.0, 90.0
SETUPS = {
    "play_before_price": "use is rising while the price is still flat",
    "supply_drain": "supply is draining to many separate buyers while the price is still flat",
    "stores_lead": "stores are raising what they pay faster than the market price is moving",
    "confirmed_breakout": "a recent spike looks like real demand and the clean price confirmed it",
    "fixed_supply": "supply is capped and more people are talking about it",
    "below_rip_value": "a sealed product costs less than its contents are worth on average",
}


def pump_label(score):
    return "pumped" if score >= PUMPED else "frothy" if score >= FROTHY else "clean"


def pump_score(r, m, prof, spike=None, alerts=None):
    """Return (score 0-100, reasons). r: a scores row, m: its metrics dict."""
    clean = r.clean_price
    if clean is None or clean != clean or clean <= 0:
        return 0.0, []
    ask_gap = m.get("ask_vs_clean") or 0
    if m.get("price_only"):
        # Only the part of the gap that is wider than this asset's own normal counts (see score.py). With too little
        # history to know its normal, the cheapest listing is not used at all.
        usual = m.get("ask_gap_usual")
        ask_gap = (1 + ask_gap) / (1 + max(usual, 0.0)) - 1 if usual is not None else 0.0
    ask = clean * (1 + ask_gap)
    shown = max(x for x in (r.naive_price, ask, clean) if x is not None and x == x)
    gap = shown / clean - 1
    ret = m.get("return_30d")
    runup = shown / (clean / (2.718281828 ** ret)) - 1 if ret is not None else None
    pts, why = 0.0, []

    def add(p, text):
        nonlocal pts
        pts += p; why.append(text)

    # While real demand reprices a card, the clean price lags on purpose and early sales sit in the
    # hold-out pile. Those are not pump signs when the spike detector found organic evidence.
    repricing = spike is not None and spike["label"] == "organic"
    if spike is not None and spike["label"] == "manufactured":
        add(35, f"spiked {spike['spike_x']:.1f}x on {spike['date']} and it looks manufactured")
    if repricing:
        pass
    elif gap >= 0.3:
        add(25, f"quoted at ${shown:,.2f}, but its typical price over two weeks is ${clean:,.2f}" if m.get("price_only")
            else f"displayed at ${shown:,.2f}, independent sales support ${clean:,.2f}")
    elif gap >= 0.15:
        add(12, f"quoted {gap:.0%} above its typical price over two weeks" if m.get("price_only")
            else f"displayed price is {gap:.0%} above what independent sales support")
    if m.get("price_only"):
        # With prices only, "organic" just means the market price moved too, which a short pump also does.
        # So these signs are not switched off by that label.
        moved, mid, off = m.get("price_moved_days_30d"), m.get("typical_listing_vs_fair"), m.get("off_30d_high")
        if mid is not None:                                     # the same rule for the typical listing
            mu = m.get("listing_gap_usual")
            mid = (1 + mid) / (1 + max(mu, 0.0)) - 1 if mu is not None else None
        if runup is not None and runup >= 0.4 and moved is not None and moved <= 5:
            add(15, f"up {runup:.0%} in 30 days while the market price moved on only {moved} days")
        if spike is not None and mid is not None and mid >= 0.4:
            add(35, f"since it spiked on {spike['date']}, the typical listing asks {mid:.0%} more than it has been selling for")
        elif runup is not None and runup >= 0.25 and mid is not None and mid >= 0.5:
            add(12, f"after a {runup:.0%} run-up, the typical listing asks {mid:.0%} more than it has been selling for")
        if spike is not None and off is not None and off >= 0.2:
            add(60 if off >= 0.4 else 40, f"already down {off:.0%} from its high since it spiked on {spike['date']}")
    if alerts:
        add(15, f"{alerts['sales']} suspicious sale(s) in two weeks, up to {alerts['times']:.1f}x the clean price")
    if (m.get("pair_repeat_share") or 0) >= 0.15:
        add(15, f"{m['pair_repeat_share']:.0%} of sales are the same buyer and seller trading repeatedly")
    if (m.get("held_sale_rate") or 0) >= 0.2 and not repricing:
        add(10, f"{m['held_sale_rate']:.0%} of sales were cancelled or failed the independence check")
    if (m.get("new_seller_share") or 0) >= 0.3:
        add(10, f"{m['new_seller_share']:.0%} of listings are from accounts under 30 days old")
    if (m.get("top_seller_share") or 0) >= 0.5:
        add(10, f"one seller holds {m['top_seller_share']:.0%} of listings")
    if (m.get("repeat_buyer_share") or 0) >= 0.4:
        add(10, f"repeat buyers took {m['repeat_buyer_share']:.0%} of copies sold")
    talk = m.get("manipulation_talk_30d") or 0
    if talk >= 3:
        add(10, f"{talk} posts this month call it a buyout, pump or manipulation")
    active, rising = m.get("sources_active") or [], m.get("sources_rising") or []
    if len(active) >= 3 and len(rising) == 1 and (m.get("mention_trend_30d") or 0) >= 0.5:
        add(8, f"chatter is rising on {rising[0]} only, not on the other {len(active) - 1} sources")
    if runup is not None and runup >= 0.25 and not repricing:
        weak = []
        ds = m.get("deck_share")
        if ds is not None and ds < 0.01 and m.get("product_type", "single") == "single":
            weak.append(f"no {prof['play_noun']}")
        b2p = m.get("buylist_to_price")
        if b2p is not None and b2p * clean / shown < 0.45:
            weak.append("stores not paying up")
        if (m.get("talk_to_trade") or 0) >= 10 and (m.get("mentions_30d") or 0) >= 30:
            weak.append("far more talk than trade")
        if (m.get("mention_trend_30d") or 0) >= 0.5 and (m.get("chatter_breadth") or 1) < 0.35:
            weak.append("chatter from a few repeat accounts")
        if weak:
            add(10 + 5 * min(len(weak), 3), f"up {runup:.0%} in 30 days with " + ", ".join(weak))
    return float(min(100.0, pts)), why


def find_setups(r, m, spike=None):
    """Return {setup_key: evidence sentence} for every setup that fires."""
    out = {}
    ret = m.get("return_30d")
    flat = ret is not None and ret <= 0.10
    play = m.get("deck_share_change_30d")
    if play is not None and play >= 0.03 and flat and m.get("product_type", "single") == "single":
        out["play_before_price"] = f"use index up {play * 100:.0f} points in 30 days, price {ret:+.0%}"
    drain = m.get("supply_trend_30d")
    if drain is not None and drain <= -0.20 and (m.get("repeat_buyer_share") or 0) < 0.3 and ret is not None and ret <= 0.15:
        out["supply_drain"] = f"listings down {-drain:.0%} in 30 days, repeat buyers only {(m.get('repeat_buyer_share') or 0):.0%} of volume"
    bl = m.get("buylist_change_30d")
    if bl is not None and ret is not None and bl >= 0.08 and bl - ret >= 0.08:
        out["stores_lead"] = f"store buylist up {bl:.0%} in 30 days against {ret:+.0%} for the price"
    if spike is not None and spike["label"] == "organic" and spike["age"] <= BREAKOUT_DAYS:
        out["confirmed_breakout"] = f"spiked {spike['spike_x']:.1f}x on {spike['date']} with organic evidence"
    capped = m.get("reprintable") is False or m.get("print_run")
    if capped and (m.get("mention_trend_30d") or 0) >= 0.3 and (m.get("chatter_breadth") or 0) >= 0.6:
        cap = f"only {int(m['print_run']):,} exist" if m.get("print_run") else "can never be reprinted"
        out["fixed_supply"] = f"{cap}; chatter up {m['mention_trend_30d']:.0%} from many accounts"
    prem = m.get("sealed_premium")
    if m.get("product_type", "single") != "single" and prem is not None and prem <= -0.15:
        out["below_rip_value"] = f"sealed at {-prem:.0%} under the ${m['rip_value']:,.2f} its contents average opened"
    return out


def blockers(r, m, prof, pump):
    """Reasons a card must not be bought, whatever its setups say."""
    out = []
    if pump >= FROTHY:
        out.append(f"pump score {pump:.0f}: price may be pushed")
    if r.clean_price is None or r.clean_price != r.clean_price or r.clean_price < MIN_PRICE:
        out.append(f"under ${MIN_PRICE:.0f}: too cheap to value reliably")
    if r.event_risk > MAX_EVENT_RISK:
        out.append("event risk inside 90 days")
    if r.overall < MIN_QUALITY:
        out.append(f"quality score {r.overall:.0f} is below {MIN_QUALITY:.0f}")
    dts, orders = r.days_to_sell, m.get("orders_30d") or 0
    need = max(3, prof["sales_depth_target"] * 0.15)
    if m.get("price_only"):
        if (m.get("price_moved_days_30d") or 0) < 4:
            out.append(f"the market price moved on only {m.get('price_moved_days_30d') or 0} of the last 30 days: too little trading to trust it")
    elif orders < need:
        out.append(f"only {orders:.0f} sales in 30 days: too little trading to trust the price")
    elif dts is not None and dts == dts and dts > MAX_DAYS_TO_SELL:
        out.append(f"about {dts:.0f} days of unsold supply at this price")
    return out


def evaluate(scores, spikes, alerts, cards, dates, asof_i=None, setup_status=None):
    """One row per card as of dates[asof_i]: pump score, setups, blockers, would_buy, entry price."""
    asof_i = len(dates) - 1 if asof_i is None else asof_i
    dpos = {d: i for i, d in enumerate(dates)}
    key_of = dict(zip(*[normalize_cards(cards)[c] for c in ("card_id", "game_key")]))
    recent = {}
    if len(spikes):
        sp = spikes[(spikes["day_index"] <= asof_i) & (spikes["day_index"] > asof_i - SPIKE_DAYS)]
        for cid, g in sp.groupby("card_id"):
            last = g.sort_values("day_index").iloc[-1]
            recent[cid] = {"label": last["label"], "spike_x": float(last["spike_x"]), "date": last["date"],
                           "age": int(asof_i - last["day_index"])}
    al = {}
    if len(alerts):
        day = alerts["date"].map(dpos)
        a = alerts[(day <= asof_i) & (day > asof_i - ALERT_DAYS)]
        for cid, g in a.groupby("card_id"):
            al[cid] = {"sales": int(g["sales"].sum()), "times": float(g["times_clean"].max())}
    rows = []
    for r in scores.itertuples():
        m = json.loads(r.metrics)
        prof = PROFILES[key_of.get(r.card_id, "default")]
        pump, why = pump_score(r, m, prof, recent.get(r.card_id), al.get(r.card_id))
        ups = find_setups(r, m, recent.get(r.card_id))
        if setup_status:                      # drop setups the backtest has shown not to work
            ups = {k: v for k, v in ups.items() if setup_status.get(k, {}).get("status") != "not working"}
        block = blockers(r, m, prof, pump)
        clean = r.clean_price
        ask_gap = m.get("ask_vs_clean")
        fair = None if clean is None or clean != clean else round(float(clean), 2)
        ask = None if fair is None or ask_gap is None else round(clean * (1 + ask_gap), 2)
        if ask is None and m.get("lowest_listing") is not None:
            ask = m["lowest_listing"]
        rows.append({"card_id": r.card_id, "asof": r.asof, "pump_score": round(pump, 1), "pump_label": pump_label(pump),
                     "pump_reasons": json.dumps(why), "setups": json.dumps(ups), "n_setups": len(ups),
                     "blockers": json.dumps(block), "passes_filters": not block,
                     "would_buy": bool(ups) and not block, "fair_price": fair, "lowest_ask": ask, "quality": r.overall})
    return pd.DataFrame(rows)
