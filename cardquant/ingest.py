"""Load real data from a folder of CSVs. This is the seam where collectors plug in.

Required files and columns:
  cards.csv      card_id, name            (optional: game, set_code, rarity, subject, variant, reprintable,
                                           print_run, rookie; see games.py)
                 official_url = the publisher's own page for the card, listing_url = where it is listed for
                 sale. Both optional; without them the app links to a search for the name instead.
                 image_url = a picture of the card on a source you trust (https only). Or give tcgplayer_id
                 (TCGplayer product id, any game) or scryfall_id (Magic) and the picture link is worked out.
                 The web app loads pictures from that source when viewed; no image files are stored here.
                 Sealed product goes in the same file: product_type = pack | box | case (default single),
                 packs = packs inside (1 for a pack), in_print = 1 if still being printed, 0 if not.
  set_contents.csv  set_code, game, card_id, pull_rate    (expected copies of that single per pack; lets the
                 model work out what a pack or box is worth opened)
  listings.csv   card_id, date, seller_id, price     (optional: venue, qty, seller_age_days)
                 one row per live listing per daily snapshot
  sales.csv      card_id, date, price     (optional: venue, qty, buyer_id, seller_id, status = settled|cancelled)
Optional files (the matching score parts are skipped when absent):
  buylist.csv    card_id, date, price
  sentiment.csv  card_id, date, mentions, unique_authors   (optional: tone -1..+1, manip_mentions)
  sentiment_sources.csv  card_id, date, source, mentions, unique_authors, tone   (the same, split by source)
  search_interest.csv    card_id, date, search_interest    (0..100, e.g. Google Trends)
                 `cardquant sentiment` builds these three from live sources; see sentiment.py
  population.csv card_id, date, graded_total          (graded copies in existence, from population reports)
  play.csv       card_id, date, deck_share            (0..1 share of top decks running the card)
  calendar.csv   card_id, date, kind, probability, note   (kind = reprint|ban|rotation|catalyst)
"""
import os
import numpy as np
import pandas as pd

REQUIRED = {"cards": ["card_id", "name"],
            "listings": ["card_id", "date", "seller_id", "price"],
            "sales": ["card_id", "date", "price"]}
OPTIONAL = {"buylist": ["card_id", "date", "price"],
            "sentiment": ["card_id", "date", "mentions", "unique_authors"],
            "play": ["card_id", "date", "deck_share"],
            "calendar": ["card_id", "date", "kind", "probability", "note"],
            "population": ["card_id", "date", "graded_total"],
            "sentiment_sources": ["card_id", "date", "source", "mentions", "unique_authors", "tone"],
            "search_interest": ["card_id", "date", "search_interest"],
            "set_contents": ["set_code", "game", "card_id", "pull_rate"],
            "quotes": ["card_id", "date", "market", "low_ask", "mid_ask"]}
DEFAULTS = {"cards": {"game": "", "set_code": "", "rarity": "", "subject": "", "variant": "", "reprintable": 1,
                      "print_run": None, "rookie": 0, "product_type": "single", "packs": None, "in_print": None},
            "listings": {"venue": "unknown", "qty": 1, "seller_age_days": 9999},
            "sales": {"venue": "unknown", "qty": 1, "buyer_id": None, "seller_id": None, "status": "settled"},
            "sentiment": {"tone": float("nan"), "manip_mentions": 0}}


def load_dir(path):
    tables = {}
    for name, cols in {**REQUIRED, **OPTIONAL}.items():
        f = os.path.join(path, f"{name}.csv")
        if not os.path.exists(f):
            if name in REQUIRED:
                raise FileNotFoundError(f"missing required file {name}.csv in {path}")
            tables[name] = pd.DataFrame(columns=cols)
            continue
        df = pd.read_csv(f)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name}.csv is missing columns {missing}")
        for col, val in DEFAULTS.get(name, {}).items():
            if col not in df.columns:
                df[col] = val
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        tables[name] = df
    s = tables["sales"]
    if s["buyer_id"].isna().all():
        # No buyer identity: treat every sale as its own buyer. Buyer-concentration checks go blind.
        s["buyer_id"] = "anon_" + s.index.astype(str)
    return tables


def from_price_history(prices):
    """Turn a long price history (card_id, date, price + optional name, game, set_code, ...) into input tables.

    Each daily price becomes one counted data point, so clean prices, steadiness, spikes on the
    price series and the backtest all work. There are no listings or buyers in such data, so the
    supply and manipulation checks are skipped and say so.
    """
    need = {"card_id", "date", "price"}
    if need - set(prices.columns):
        raise ValueError(f"price history needs columns {sorted(need)}")
    p = prices.dropna(subset=["price"]).copy()
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p["price"] = pd.to_numeric(p["price"], errors="coerce")
    p = p[p["price"] > 0]
    meta = [c for c in ("name", "game", "set_code", "rarity", "subject", "variant", "reprintable", "print_run", "rookie",
                        "product_type", "packs", "in_print", "official_url", "listing_url", "image_url", "tcgplayer_id",
                        "scryfall_id") if c in p.columns]
    cards = p.groupby("card_id")[meta].first().reset_index() if meta else p[["card_id"]].drop_duplicates()
    if "name" not in cards.columns:
        cards["name"] = cards["card_id"]
    sales = p[["card_id", "date", "price"]].assign(venue="history", qty=1, status="settled", seller_id=None)
    sales["buyer_id"] = "day_" + sales["date"]            # one independent data point per day
    empty = lambda cols: pd.DataFrame(columns=cols)
    # The raw quote each day: the price itself, plus the lowest and the typical listing when the source has them
    # (optional columns low_price and mid_price).
    quotes = p[["card_id", "date"]].assign(market=p["price"],
                                           low_ask=pd.to_numeric(p["low_price"], errors="coerce") if "low_price" in p.columns else np.nan,
                                           mid_ask=pd.to_numeric(p["mid_price"], errors="coerce") if "mid_price" in p.columns else np.nan)
    return {"cards": cards, "sales": sales.reset_index(drop=True),
            "listings": empty(["card_id", "date", "venue", "seller_id", "price", "qty", "seller_age_days"]),
            **{name: empty(cols) for name, cols in OPTIONAL.items()}, "quotes": quotes.reset_index(drop=True)}


def mtgjson_to_prices(path, source="tcgplayer", finish="normal", game="Magic: The Gathering"):
    """Read MTGJSON's AllPrices.json into a long price table. Layout assumed:
    data[uuid].paper[source].retail[finish][date] = price. Not tested against the live file."""
    import json
    with open(path) as f:
        data = json.load(f)["data"]
    rows = [(uuid, d, pr) for uuid, card in data.items()
            for d, pr in card.get("paper", {}).get(source, {}).get("retail", {}).get(finish, {}).items() if pr]
    return pd.DataFrame(rows, columns=["card_id", "date", "price"]).assign(game=game)
