"""Grade a person's own collection.

A collection comes in as a CSV exported from a collection app (Collectr, the TCGplayer app,
a spreadsheet). Column names differ between apps, so headers are matched against a list of
aliases; only a card reference (an id or a name) is required.

The portfolio grade blends three things:
  75%  value-weighted card score      are the cards you hold individually sound?
  15%  diversification                is the value spread out, or riding on one card or set?
  10%  exit liquidity                 how long would it take the market to absorb your copies?
The report also shows what share of the value is exposed to reprint/ban/rotation risk, to
manipulation risk, and how far the usual "market price" overstates the collection.
This organises evidence about a collection. It is not advice to buy or sell.
"""
import io
import json
import re
import uuid
import numpy as np
import pandas as pd
from .games import PROFILES, game_key
from .score import GRADES, WEIGHTS, normalize_cards

ALIASES = {
    "card_id": ["card_id", "card id", "id", "product id", "productid", "tcgplayer id", "tcgplayer product id", "sku"],
    "name": ["product name", "name", "card name", "card", "product", "simple name", "title", "item"],
    "set": ["set", "set name", "set code", "edition", "expansion", "series", "group"],
    "game": ["game", "category", "tcg", "sport", "product line"],
    "qty": ["quantity", "qty", "count", "owned", "amount", "total quantity", "add to quantity"],
    "cost": ["average cost paid", "purchase price", "price bought", "my price", "price paid", "cost", "cost basis", "buy price", "acquisition price", "paid"],
    "condition": ["grade", "condition", "card condition", "grading", "variance", "printing"],
}
BLEND = {"cards": 0.75, "diversification": 0.15, "exit": 0.10}


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _money(x):
    try:
        return float(re.sub(r"[^0-9.\-]", "", str(x))) if str(x).strip() not in ("", "nan", "None") else np.nan
    except ValueError:
        return np.nan


def parse_collection(csv_text):
    """Return (holdings DataFrame, columns used). Raises ValueError if no card reference column."""
    csv_text = re.sub(r"^sep=.?\r?\n", "", str(csv_text).lstrip("\ufeff"), flags=re.I)      # some apps put a "sep=," line first
    raw = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    heads = {_norm(c): c for c in raw.columns}
    used = {field: next((heads[a] for a in names if a in heads), None) for field, names in ALIASES.items()}
    if not used["card_id"] and not used["name"]:
        raise ValueError(f"no card id or name column found; saw columns {list(raw.columns)}")
    h = pd.DataFrame({"row": np.arange(len(raw)) + 2})
    for field in ["card_id", "name", "set", "game", "condition"]:
        h[field] = raw[used[field]].str.strip() if used[field] else ""
    h["qty"] = pd.to_numeric(raw[used["qty"]], errors="coerce").fillna(1) if used["qty"] else 1.0
    h["cost"] = raw[used["cost"]].map(_money) if used["cost"] else np.nan
    h = h[(h["qty"] > 0) & ((h["card_id"] != "") | (h["name"] != ""))].reset_index(drop=True)
    return h, {k: v for k, v in used.items() if v}


def match_holdings(holdings, cards):
    """Attach our card_id to each holding. Returns (matched, unmatched rows with a reason)."""
    cards = normalize_cards(cards)
    ids = set(cards["card_id"])
    by_name = {}
    for r in cards.itertuples():
        by_name.setdefault(_norm(r.name), []).append(r)
    out, miss = [], []
    for h in holdings.itertuples():
        cid = h.card_id if h.card_id in ids else None
        reason = ""
        if cid is None:
            cands = by_name.get(_norm(h.name), []) if h.name else []
            if len(cands) > 1 and h.game and game_key(h.game) != "default":
                cands = [c for c in cands if c.game_key == game_key(h.game)] or cands
            if len(cands) > 1 and h.set:
                s = _norm(h.set)
                narrowed = [c for c in cands if _norm(getattr(c, "set_code", "")) and _norm(c.set_code) in s.split() + [s]]
                cands = narrowed or cands
            if len(cands) == 1:
                cid = cands[0].card_id
            else:
                reason = "several cards share this name; add the set or an id" if cands else "card not in our catalogue"
        if cid:
            out.append((cid, h.qty, h.cost, h.condition))
        else:
            miss.append({"row": int(h.row), "name": h.name or h.card_id, "set": h.set, "reason": reason})
    m = pd.DataFrame(out, columns=["card_id", "qty", "cost", "condition"])
    if len(m):
        m["cost_total"] = m["cost"] * m["qty"]
        m = m.groupby("card_id").agg(qty=("qty", "sum"), cost_total=("cost_total", lambda s: s.sum(min_count=1)),
                                     condition=("condition", lambda s: ", ".join(sorted({x for x in s if x})))).reset_index()
    return m, miss


def _grade(score):
    _, g, word = next(t for t in GRADES if score >= t[0])
    return g, word


def grade_portfolio(matched, scores, cards, unmatched=()):
    """matched: card_id, qty, cost_total, condition. scores: the scores table. Returns a JSON-ready report."""
    if matched.empty:
        return {"holdings": [], "unmatched": list(unmatched), "note": "no holdings matched our catalogue"}
    cards = normalize_cards(cards)
    d = matched.merge(scores, on="card_id", how="left").merge(
        cards[["card_id", "name", "set_code", "game_key", "subject", "variant", "product_type"]], on="card_id", how="left")
    d["game"] = d["game_key"].map(lambda k: PROFILES.get(k, PROFILES["default"])["label"])
    d["metrics"] = d["metrics"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    d["case"] = d["case"].map(lambda s: json.loads(s) if isinstance(s, str) else {"for": [], "against": []})
    d["value"] = d["qty"] * d["clean_price"].fillna(0)
    d["naive_value"] = d["qty"] * d["naive_price"].fillna(d["clean_price"]).fillna(0)
    total = float(d["value"].sum())
    if total <= 0:
        return {"holdings": [], "unmatched": list(unmatched), "note": "matched cards have no price yet"}
    d["weight"] = d["value"] / total
    rate = d["metrics"].map(lambda m: (m.get("orders_30d") or 0) / 30)
    d["exit_days"] = np.where(rate > 0, d["qty"] / rate.replace(0, np.nan), np.inf)
    d["spikes"] = d["metrics"].map(lambda m: m.get("manufactured_spikes") or 0)
    w = d["weight"]

    def wavg(col):
        ok = d[col].notna()
        return float((d.loc[ok, col] * w[ok]).sum() / w[ok].sum()) if ok.any() else None

    card_score = wavg("overall")
    hhi = float((w ** 2).sum())
    n_eff = 1 / hhi
    by_set = d.groupby(d["game_key"] + ":" + d["set_code"])["weight"].sum().sort_values(ascending=False)
    by_game = d.groupby("game")["weight"].sum().sort_values(ascending=False)
    subj = d[d["subject"] != ""].groupby(["game_key", "subject"])["weight"].sum().sort_values(ascending=False)
    set_hhi = float((by_set ** 2).sum())
    diversification = 100 * float(np.clip(0.6 * (1 - (hhi - 0.05) / 0.45) + 0.4 * (1 - (set_hhi - 0.15) / 0.6), 0, 1))
    exit_w = float((np.minimum(d["exit_days"], 365) * w).sum())
    exit_score = 100 * float(np.clip(1 - np.log(max(exit_w, 1)) / np.log(180), 0, 1))
    score = BLEND["cards"] * card_score + BLEND["diversification"] * diversification + BLEND["exit"] * exit_score
    grade, word = _grade(score)

    event = float(w[d["event_risk"] > 0].sum())
    fragile = float(w[(d["overall"] < 50) | (d["spikes"] > 0)].sum())
    slow = float(w[d["exit_days"] > 60].sum())
    overstated = float((d["naive_value"] - d["value"]).clip(lower=0).sum())
    cost_known = d["cost_total"].notna()
    cost = float(d.loc[cost_known, "cost_total"].sum()) if cost_known.any() else None
    gain = float(d.loc[cost_known, "value"].sum() - cost) if cost else None

    top = d.sort_values("weight", ascending=False).iloc[0]
    strengths, risks = [], []
    if card_score >= 70:
        strengths.append(f"the cards you hold score {card_score:.0f} on average, weighted by value")
    if n_eff >= 8:
        strengths.append(f"value is spread out: it behaves like {n_eff:.0f} equal positions")
    if exit_w <= 21:
        strengths.append(f"liquid: the market absorbs your copies in about {exit_w:.0f} days on average")
    if event == 0:
        strengths.append("no holding has a reprint, ban or rotation risk recorded for the next 90 days")
    if fragile <= 0.05:
        strengths.append("almost none of the value sits in fragile or manipulated cards")
    if top["weight"] >= 0.25:
        risks.append(f"{top['weight']:.0%} of the value is one card: {top['name']}")
    if by_set.iloc[0] >= 0.5 and len(by_set) > 1:
        risks.append(f"{by_set.iloc[0]:.0%} of the value is in one set ({by_set.index[0].split(':', 1)[1]})")
    if len(subj) and subj.iloc[0] >= 0.35 and subj.iloc[0] > top["weight"] + 0.05:
        gk, who = subj.index[0]
        risks.append(f"{subj.iloc[0]:.0%} of the value rides on one {PROFILES[gk]['subject_noun']}: {who}")
    if len(by_game) > 1 and by_game.iloc[0] < 0.7:
        strengths.append(f"spread across {len(by_game)} games, the largest at {by_game.iloc[0]:.0%}")
    if event >= 0.1:
        risks.append(f"{event:.0%} of the value faces a reprint, ban or rotation risk within 90 days")
    if fragile >= 0.15:
        risks.append(f"{fragile:.0%} of the value is in cards graded D or F, or with a manufactured spike on record")
    if slow >= 0.2:
        risks.append(f"{slow:.0%} of the value would take over 60 days to sell at the market's pace")
    if overstated >= 0.05 * total:
        risks.append(f"the usual market price overstates this collection by ${overstated:,.0f} against the clean price")
    if card_score < 55:
        risks.append(f"the cards you hold score only {card_score:.0f} on average, weighted by value")

    d["drag"] = d["weight"] * (100 - d["overall"].fillna(50))
    holdings = []
    for r in d.sort_values("value", ascending=False).itertuples():
        holdings.append({
            "card_id": r.card_id, "name": r.name, "game": r.game, "set_code": r.set_code,
            "subject": r.subject or None, "variant": r.variant or None, "product_type": r.product_type,
            "rip_value_each": r.metrics.get("rip_value"), "qty": float(r.qty),
            "condition_note": r.condition or None,
            "clean_price": r.clean_price, "value": round(r.value, 2), "weight": round(r.weight, 4),
            "cost": None if r.cost_total != r.cost_total else round(r.cost_total, 2),
            "gain": None if r.cost_total != r.cost_total else round(r.value - r.cost_total, 2),
            "grade": r.grade, "overall": r.overall, **{k: (None if getattr(r, k) != getattr(r, k) else getattr(r, k)) for k in WEIGHTS},   # an empty sub-score stays empty, never NaN
            "event_risk": r.event_risk, "verdict": r.verdict,
            "exit_days": None if not np.isfinite(r.exit_days) else round(float(r.exit_days), 1),
            "reasons_for": r.case["for"][:3], "risks": r.case["against"][:3],
        })
    return {
        "grade": grade, "meaning": word, "score": round(score, 1),
        "parts": {"card_quality": round(card_score, 1), "diversification": round(diversification, 1),
                  "exit_liquidity": round(exit_score, 1), "blend": BLEND},
        "sub_scores": {k: None if wavg(k) is None else round(wavg(k), 1) for k in WEIGHTS},
        "value": round(total, 2), "naive_value": round(float(d["naive_value"].sum()), 2),
        "overstated_by": round(overstated, 2), "cost": None if cost is None else round(cost, 2),
        "gain": None if gain is None else round(gain, 2),
        "cards": int(len(d)), "copies": float(d["qty"].sum()), "effective_positions": round(n_eff, 1),
        "exposure": {"event_risk": round(event, 3), "fragile_or_manipulated": round(fragile, 3),
                     "slow_to_sell": round(slow, 3), "largest_card": round(float(top["weight"]), 3),
                     "largest_set": round(float(by_set.iloc[0]), 3)},
        "avg_exit_days": round(exit_w, 1),
        "by_grade": {g: round(float(v), 3) for g, v in d.groupby("grade")["weight"].sum().sort_index().items()},
        "by_set": {str(k): round(float(v), 3) for k, v in by_set.items()},
        "by_game": {str(k): round(float(v), 3) for k, v in by_game.items()},
        "by_product_type": {str(k): round(float(v), 3) for k, v in d.groupby("product_type")["weight"].sum().sort_values(ascending=False).items()},
        "by_subject": {f"{who}": round(float(v), 3) for (_, who), v in subj.head(10).items()},
        "strengths": strengths, "risks": risks,
        "biggest_drags": [{"card_id": r.card_id, "name": r.name, "weight": round(r.weight, 3), "grade": r.grade,
                           "why": (r.case["against"] or [r.verdict])[0]}
                          for r in d.sort_values("drag", ascending=False).head(5).itertuples() if r.overall == r.overall and r.overall < 65],
        "holdings": holdings, "unmatched": list(unmatched),
        "note": "Cards are priced as ungraded copies; condition and grade are shown but not priced. Not financial advice.",
    }


def grade_csv(csv_text, scores, cards):
    holdings, used = parse_collection(csv_text)
    matched, miss = match_holdings(holdings, cards)
    rep = grade_portfolio(matched, scores, cards, miss)
    rep["import"] = {"rows_read": int(len(holdings)), "rows_matched": int(len(holdings) - len(miss)),
                     "rows_unmatched": len(miss), "columns_used": used}
    return rep, matched


def web_config():
    """What the saved page needs to grade a collection without the server (the grade block in web/index.html)."""
    from .games import _ALIASES
    return {"aliases": ALIASES, "blend": BLEND, "grades": [list(g) for g in GRADES], "sub_scores": list(WEIGHTS),
            "game_aliases": {a: k for k, names in _ALIASES.items() for a in names},
            "profiles": {k: {"label": v["label"], "subject_noun": v["subject_noun"]} for k, v in PROFILES.items()}}


def new_id():
    return uuid.uuid4().hex
