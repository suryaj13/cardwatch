"""Scan every card in a price band and call out the ones that look speculative or fishy.

Three kinds of callout, each built only from numbers already in the score:
  fishy        signs the displayed price was pushed: a manufactured-looking spike, suspicious
               sales, the same buyer and seller trading back and forth, cancelled orders,
               brand-new sellers holding the supply, or a market price far above the clean price
  speculative  the displayed price has run up while the evidence of demand is weak: no
               tournament play, stores not paying up, more talk than trade, or chatter from few accounts
  thin         nothing has happened yet, but very little money would move the price

Every callout lists its evidence and what would clear it. Callouts are about cards and
patterns in public market data. They never name a seller or buyer, and a pattern is not
proof of intent: word any post as "looks like", not "is".
"""
import json
import pandas as pd
from .games import PROFILES
from .score import normalize_cards

RECENT_SPIKE_DAYS, RECENT_ALERT_DAYS = 21, 14
ORDER = {"fishy": 0, "speculative": 1, "thin": 2}


def build_callouts(scores, spikes, alerts, cards, min_price=None, max_price=None, min_severity=0.35, game=None):
    """Return a list of callouts, most severe first.

    The price band applies to the displayed price. Left as None, each card uses its own game's
    mid-price band (see games.py). game limits the scan to one game key, e.g. "pokemon".
    """
    if scores.empty:
        return []
    asof = pd.Timestamp(scores["asof"].iloc[0])
    names = normalize_cards(cards).set_index("card_id")
    recent_spikes, recent_alerts = {}, {}
    if len(spikes):
        sp = spikes[(asof - pd.to_datetime(spikes["date"])).dt.days.between(0, RECENT_SPIKE_DAYS)]
        recent_spikes = {cid: g.sort_values("date").iloc[-1] for cid, g in sp.groupby("card_id")}
    if len(alerts):
        al = alerts[(asof - pd.to_datetime(alerts["date"])).dt.days.between(0, RECENT_ALERT_DAYS)]
        recent_alerts = {cid: g for cid, g in al.groupby("card_id")}

    out = []
    for r in scores.itertuples():
        m = json.loads(r.metrics)
        clean = r.clean_price
        if clean is None or clean != clean:
            continue
        ask = clean * (1 + (m.get("ask_vs_clean") or 0))
        shown = max(x for x in (r.naive_price, ask, clean) if x is not None and x == x)
        gk = names.at[r.card_id, "game_key"] if r.card_id in names.index else "default"
        if game and gk != game:
            continue
        prof = PROFILES[gk]
        lo = prof["price_band"][0] if min_price is None else min_price
        hi = prof["price_band"][1] if max_price is None else max_price
        if not (lo <= shown <= hi):
            continue
        ret = m.get("return_30d")
        clean_then = clean / (2.718281828 ** ret) if ret is not None else None
        runup = shown / clean_then - 1 if clean_then else None
        gap = shown / clean - 1

        fishy, spec, clears = [], [], []
        sp = recent_spikes.get(r.card_id)
        if sp is not None and sp["label"] == "manufactured":
            why = [e.replace("[manufactured] ", "") for e in str(sp["evidence"]).split(" | ") if e.startswith("[manufactured]")]
            fishy.append((0.45, f"spiked {sp['spike_x']:.1f}x on {sp['date']} and it looks manufactured: " + "; ".join(why[:3])))
            clears.append("five or more independent buyers paying the new price")
        al = recent_alerts.get(r.card_id)
        if al is not None:
            fishy.append((0.25, f"{int(al['sales'].sum())} suspicious sale(s) in two weeks, up to {al['times_clean'].max():.1f}x the clean price"))
        if (m.get("pair_repeat_share") or 0) >= 0.15:
            fishy.append((0.30, f"{m['pair_repeat_share']:.0%} of this month's sales are the same buyer and seller trading repeatedly"))
        if (m.get("held_sale_rate") or 0) >= 0.2:
            fishy.append((0.20, f"{m['held_sale_rate']:.0%} of this month's sales were cancelled or failed the independence check"))
        if gap >= 0.3:
            fishy.append((0.30, f"displayed at ${shown:,.2f} but independent sales support ${clean:,.2f} ({gap:.0%} gap)"))
            clears.append("the clean price rising to meet the displayed price")
        if (m.get("new_seller_share") or 0) >= 0.3:
            fishy.append((0.20, f"{m['new_seller_share']:.0%} of listings come from accounts under 30 days old"))
        if (m.get("top_seller_share") or 0) >= 0.5:
            fishy.append((0.20, f"one seller holds {m['top_seller_share']:.0%} of the listings"))
            clears.append("more sellers listing copies")
        if (m.get("repeat_buyer_share") or 0) >= 0.4:
            fishy.append((0.15, f"repeat buyers took {m['repeat_buyer_share']:.0%} of copies sold this month"))

        if runup is not None and runup >= 0.25:
            weak = []
            ds = m.get("deck_share")
            if ds is not None and ds < 0.01 and m.get("product_type", "single") == "single":
                weak.append((0.20, f"no {prof['play_noun']} behind it"))
            b2p = m.get("buylist_to_price")
            if b2p is not None and b2p * clean / shown < 0.45:
                weak.append((0.20, f"stores pay only {b2p * clean / shown:.0%} of the displayed price in cash"))
            if (m.get("talk_to_trade") or 0) >= 10 and (m.get("mentions_30d") or 0) >= 30:
                weak.append((0.15, f"{m['talk_to_trade']:.0f} posts for every copy sold"))
            if (m.get("mention_trend_30d") or 0) >= 0.5 and (m.get("chatter_breadth") or 1) < 0.35:
                weak.append((0.20, "chatter is up but mostly from a few repeat accounts"))
            if (m.get("sale_day_share") or 1) < 0.3:
                weak.append((0.15, f"a sale on only {m['sale_day_share']:.0%} of days this month"))
            if weak:
                spec.append((0.25, f"displayed price is up {runup:.0%} in 30 days"))
                spec += weak
                clears.append(f"stronger {prof['play_noun']}, a rising store buylist, or broader buying")
        prem = m.get("sealed_premium")
        if prem is not None and prem >= 1.0 and (m.get("sealed_premium_change_30d") or 0) >= 0.15:
            spec.append((0.40, f"sealed at {prem + 1:.1f}x what its contents average opened, and that gap grew {m['sealed_premium_change_30d'] * 100:.0f} points in 30 days"))
            clears.append("the singles inside rising to justify the sealed price")
        thin = []
        if r.cost_to_move is not None and r.cost_to_move == r.cost_to_move and r.cost_to_move < max(250, 5 * shown):
            thin.append((0.40, f"${r.cost_to_move:,.0f} buys all {r.copies_to_move} copies within 50% of the lowest ask"))
        if (m.get("next_copy_premium") or 0) >= 0.5:
            thin.append((0.15, f"the 5th-cheapest copy already costs {m['next_copy_premium']:.0%} more than the cheapest"))

        f_sev = min(1.0, sum(w for w, _ in fishy)); s_sev = min(1.0, sum(w for w, _ in spec)); t_sev = min(1.0, sum(w for w, _ in thin))
        kind, sev, ev = max((("fishy", f_sev, fishy), ("speculative", s_sev, spec), ("thin", t_sev, thin)),
                            key=lambda t: (t[1], -ORDER[t[0]]))
        if sev < min_severity:
            continue
        extra = [t for k, _, e in (("fishy", f_sev, fishy), ("speculative", s_sev, spec), ("thin", t_sev, thin)) if k != kind for _, t in e]
        if kind == "thin":
            clears = ["more copies listed near the market price"]
        out.append({
            "card_id": r.card_id, "name": names.at[r.card_id, "name"] if r.card_id in names.index else r.card_id,
            "set_code": names.at[r.card_id, "set_code"] if r.card_id in names.index and "set_code" in names.columns else None,
            "game": prof["label"], "game_key": gk, "product_type": m.get("product_type", "single"),
            "subject": (names.at[r.card_id, "subject"] or None) if r.card_id in names.index else None,
            "variant": (names.at[r.card_id, "variant"] or None) if r.card_id in names.index else None,
            "kind": kind, "severity": round(sev, 2), "grade": r.grade, "overall": r.overall,
            "displayed_price": round(shown, 2), "clean_price": round(clean, 2),
            "runup_30d": None if runup is None else round(runup, 3), "cost_to_move": r.cost_to_move,
            "evidence": [t for _, t in sorted(ev, key=lambda e: -e[0])], "also": extra[:3],
            "would_clear_it": list(dict.fromkeys(clears))[:2], "score_confidence": r.score_confidence,
        })
    return sorted(out, key=lambda c: (-c["severity"], ORDER[c["kind"]], c["card_id"]))


def render_markdown(callouts, scorecard=None, top=15, min_price=None, max_price=None, simulated=False):
    """A shareable report. Wording stays at 'looks like': these are patterns, not proof."""
    titles = {"fishy": "Something looks off", "speculative": "Running on hype", "thin": "Easy to push"}
    n = {k: sum(c["kind"] == k for c in callouts) for k in titles}
    lines = [f"# Card market callouts, {scorecard['asof'] if scorecard else ''}".rstrip(", "), ""]
    if simulated:
        lines += ["> SAMPLE OUTPUT FROM SIMULATED DATA. Card names and numbers are not real. Do not publish.", ""]
    band = (f"displayed between ${min_price:,.0f} and ${max_price:,.0f}" if min_price is not None and max_price is not None
            else "in each game's mid-price band")
    games = sorted({c["game"] for c in callouts})
    lines += [f"Scanned {', '.join(games) if games else 'all games'}: cards {band}. "
              f"{len(callouts)} called out: {n['fishy']} where something looks off, {n['speculative']} running on hype, "
              f"{n['thin']} easy to push.", ""]
    for kind, title in titles.items():
        part = [c for c in callouts if c["kind"] == kind][:top]
        if not part:
            continue
        lines += [f"## {title}", ""]
        for c in part:
            price = (f"displayed ${c['displayed_price']:,.2f}, clean ${c['clean_price']:,.2f}"
                     if c["displayed_price"] >= 1.05 * c["clean_price"] else f"${c['clean_price']:,.2f}")
            tag = " · ".join(x for x in (c["game"], c["set_code"], c.get("variant") if c.get("product_type", "single") == "single" else c["product_type"]) if x)
            lines.append(f"**{c['name']}** ({tag}) · {price} · grade {c['grade']}")
            lines += [f"- {e}" for e in c["evidence"]]
            if c["would_clear_it"]:
                lines.append(f"- *What would change this:* {'; '.join(c['would_clear_it'])}")
            lines.append("")
    if scorecard and scorecard.get("by_label", {}).get("manufactured", {}).get("with_outcome"):
        b = scorecard["by_label"]["manufactured"]
        lines += ["## Track record", "",
                  f"Of {b['with_outcome']} past spikes labelled manufactured, {b['share_gave_back_half']:.0%} gave back at least "
                  f"half the spike within {scorecard['horizon_days']} days.", ""]
    lines += ["## How to read this", "",
              "- *Clean price* counts only paid sales from independent buyers. *Displayed price* is what a typical site shows.",
              "- These are patterns in public market data. They are not proof that anyone did anything wrong, and no seller or buyer is named.",
              "- Nothing here is advice to buy or sell.", ""]
    return "\n".join(lines)
