"""Run everything: inputs -> clean prices -> daily signals -> spikes -> scores -> track record."""
import numpy as np
import pandas as pd
from . import store
from .book import build_daily
from .pricing import price_series
from .scorecard import add_outcomes, summarize
from .score import WEIGHTS, normalize_cards, score_cards
from .signals import evaluate
from .spikes import find_spikes
from .validate import HORIZON, sale_alerts, validate_score

HISTORY_STEP, HISTORY_POINTS, MIN_HISTORY, VALIDATE_STEP = 7, 9, 45, 15


def run(tables, weights=None, setup_status=None):
    """weights and setup_status come from earlier tuning and backtest runs, when there are any."""
    listings, sales, cards = tables.get("listings"), tables["sales"], normalize_cards(tables["cards"])
    if "seller_id" not in sales.columns:
        sales = sales.assign(seller_id=None)
    if listings is None or listings.empty:
        listings = pd.DataFrame(columns=["card_id", "date", "venue", "seller_id", "price", "qty", "seller_age_days"])
        tables = {**tables, "listings": listings}
    # Price-only data (a daily price per card, no individual sales or listings): every check that needs buyers,
    # sellers or order counts is switched off instead of being fed one made-up buyer per day.
    price_only = bool(listings.empty and len(sales) and "venue" in sales.columns and (sales["venue"] == "history").all())
    dates = np.array(sorted(set(listings["date"]) | set(sales["date"])), dtype=object)
    dpos = {d: i for i, d in enumerate(dates)}
    grid = pd.MultiIndex.from_product([cards["card_id"], dates], names=["card_id", "date"]).to_frame(index=False)
    prices, marked = price_series(sales, dates)
    marked["day"] = marked["date"].map(dpos)
    prices = grid.merge(prices, on=["card_id", "date"], how="left")
    prices[["n_counted", "confidence"]] = prices[["n_counted", "confidence"]].fillna(0)
    daily = build_daily({**tables, "cards": cards}, prices, marked, dpos)
    daily["price_only"] = int(price_only)
    daily_by = {cid: g.reset_index(drop=True) for cid, g in daily.groupby("card_id", sort=False)}
    calendar = tables.get("calendar")
    if calendar is None or calendar.empty:
        calendar = pd.DataFrame(columns=["card_id", "date", "kind", "probability", "note"])
    spikes = add_outcomes(find_spikes(daily, marked, calendar, dates, dict(zip(cards["card_id"], cards["game_key"]))), daily, dates)

    last = len(dates) - 1
    scores = score_cards(daily_by, spikes, calendar, dates, marked, cards, weights=weights)
    hist = []
    for i in range(last - HISTORY_STEP * (HISTORY_POINTS - 1), last, HISTORY_STEP):
        if i >= MIN_HISTORY:
            hist.append(score_cards(daily_by, spikes, calendar, dates, marked, cards, asof_i=i, weights=weights))
    hist.append(scores)
    score_history = pd.concat(hist)[["card_id", "asof", "overall", *WEIGHTS, "clean_price", "cost_to_move"]].reset_index(drop=True)

    scored = [(i, score_cards(daily_by, spikes, calendar, dates, marked, cards, asof_i=i, weights=weights))
              for i in range(MIN_HISTORY, last - HORIZON + 1, VALIDATE_STEP)]
    validation = (validate_score(scored, daily_by, spikes, dates) if scored
                  else {"note": f"needs {MIN_HISTORY + HORIZON} days of data"})
    truth = tables.get("truth")
    card = summarize(spikes, truth if truth is not None and len(truth) else None)
    card.update(asof=str(dates[-1]), cards=int(len(cards)), days=int(len(dates)), score_validation=validation)
    alerts = sale_alerts(marked.iloc[:0] if price_only else marked, daily)
    signals = evaluate(scores, spikes, alerts, cards, dates, setup_status=setup_status)
    card["pump"] = signals["pump_label"].value_counts().to_dict()
    card["would_buy"] = int(signals["would_buy"].sum())
    card["tuned_weights_used"] = sorted(weights) if weights else []
    card["games"] = cards["game_key"].value_counts().to_dict()
    card["has_listings"] = bool(len(listings))
    card["price_only"] = price_only
    return {"cards": cards, "daily": daily, "sales_marked": marked, "spikes": spikes, "scores": scores,
            "score_history": score_history, "alerts": alerts, "signals": signals, "scorecard": card}


def run_db(path):
    con = store.connect(path)
    tables = {n: store.load(con, n) for n in store.INPUT_TABLES}
    res = run(tables, store.load_meta(con, "tuned_weights"), store.load_meta(con, "setup_status"))
    for name in ["cards", "daily", "sales_marked", "spikes", "scores", "score_history", "alerts", "signals"]:
        store.save(con, name, res[name])
    store.save_meta(con, "scorecard", res["scorecard"])
    con.close()
    return res
