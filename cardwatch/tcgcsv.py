"""Real cards and sealed product from TCGCSV (https://tcgcsv.com), a free daily mirror of TCGplayer's catalog and prices.

    cardwatch tcgcsv --data data/tcgcsv --db market.db --games magic,pokemon,one_piece --top 1000

What it brings in, per product and printing: the real name, set, rarity, card number, the TCGplayer product page,
the product picture, and three prices a day: market (follows recent sales), low (cheapest listing, any condition)
and mid (the typical listing). History comes from TCGCSV's daily price archive, which starts on 2024-02-08.

What it cannot bring in: individual sales, listings, sellers or buyers. TCGplayer does not publish them, so the
pipeline runs in price-only mode and the buyer and seller checks stay switched off.

This follows TCGCSV's usage guidelines (https://tcgcsv.com/docs):
  - one sync a day at most; `last-updated.txt` is checked first and nothing is fetched if it has not changed
  - a named User-Agent and a pause between requests
  - everything is saved under --data and the app reads from there, never from TCGCSV directly
  - each day's price archive is downloaded once, for the backfill only, and never again; later days are added
    from the small per-set price files
"""
import gzip
import io
import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

BASE = "https://tcgcsv.com"
USER_AGENT = "cardwatch/0.1 (+https://github.com/suryaj13/cardwatch)"
ARCHIVE_START = date(2024, 2, 8)
GAMES = {       # our key -> (TCGplayer category names to look for, label shown in the app)
    "magic": (("magic", "magic: the gathering"), "Magic: The Gathering"),
    "pokemon": (("pokemon",), "Pokémon"),
    "one_piece": (("one piece card game", "one piece", "one piece tcg"), "One Piece"),
}
# Things TCGplayer sells next to cards that are neither a card nor sealed product worth tracking.
SKIP_WORDS = ("code card", "sleeve", "playmat", "play mat", "binder", "deck box", "dice", "portfolio", "toploader",
              "storage box", "card box", "life counter", "coin", "pin ", "plush", "poster", "token pack")
PRICE_COLS = ["date", "card_id", "market", "low", "mid"]


class Client:
    """The only thing that talks to TCGCSV. Named User-Agent, a pause after every request, and a request count."""

    def __init__(self, session=None, pause=0.15, base=BASE):
        if session is None:
            import requests
            session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        self.session, self.pause, self.base, self.requests = session, pause, base, 0

    def _get(self, path, **kw):
        for wait in (30, 90, 180, None):      # told to slow down: wait as long as asked (or longer each time), then try again
            r = self.session.get(self.base + path, timeout=60, **kw)
            self.requests += 1
            time.sleep(self.pause)
            if r.status_code != 429 or wait is None:
                return r
            asked = str((getattr(r, "headers", None) or {}).get("Retry-After", ""))
            time.sleep(min(max(int(asked) if asked.isdigit() else 0, wait), 600) if self.pause else 0)

    def results(self, path):
        r = self._get(path)
        if r.status_code == 404:              # TCGplayer answers 404 for an empty group
            return []
        r.raise_for_status()
        return r.json().get("results") or []

    def text(self, path):
        r = self._get(path); r.raise_for_status()
        return r.text

    def download(self, path, dest):
        """Returns False when the file does not exist (a day TCGCSV has no archive for), None when still told to slow down."""
        r = self._get(path)
        if r.status_code == 404:
            return False
        if r.status_code == 429:
            return None
        r.raise_for_status()
        Path(dest).write_bytes(r.content)
        time.sleep(self.pause * 20)           # archives are big files: a longer gap between them (3 seconds by default)
        return True


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s or "").lower()).strip("-")


def card_id(product_id, sub_type):
    return f"tcg{int(product_id)}-{_slug(sub_type) or 'normal'}"


def classify(product):
    """single, pack, box, case, sealed (other sealed product), or None for things not worth tracking."""
    ext = {e.get("name"): e.get("value") for e in product.get("extendedData") or []}
    name = " " + str(product.get("name") or "").lower() + " "
    if "Number" in ext or "Rarity" in ext:
        return "single"
    if any(w in name for w in SKIP_WORDS):
        return None
    if re.search(r"\bcase\b", name):
        return "case"
    if re.search(r"\b(booster|display) box\b|\bbooster display\b", name):
        return "box"
    if re.search(r"\bpack\b|\bbooster\b", name) and not re.search(r"\b(box|bundle|deck|kit|collection|tin|set)\b", name):
        return "pack"
    return "sealed"


def base_name(name):
    """'Monkey.D.Luffy (119) (Alternate Art)' -> 'Monkey.D.Luffy': the part a publisher's own search understands."""
    return re.sub(r"\s*[\(\[].*$", "", str(name or "")).split(" - ")[0].strip()


def assets_from(products, prices, group, game_label):
    """One row per product and printing that has a market price today."""
    by_product = {}
    for p in prices:
        by_product.setdefault(p.get("productId"), []).append(p)
    rows = []
    for prod in products:
        kind = classify(prod)
        if kind is None:
            continue
        ext = {e.get("name"): e.get("value") for e in prod.get("extendedData") or []}
        for pr in by_product.get(prod.get("productId"), []):
            if pr.get("marketPrice") is None:
                continue
            sub = pr.get("subTypeName") or "Normal"
            rows.append({
                "card_id": card_id(prod["productId"], sub), "name": prod.get("name") or prod.get("cleanName") or "",
                "game": game_label, "set_code": group.get("abbreviation") or group.get("name") or "",
                "set_name": group.get("name") or "", "rarity": ext.get("Rarity") or ("Sealed" if kind != "single" else ""),
                "number": ext.get("Number") or "", "subject": base_name(prod.get("name")) if kind == "single" else "",
                "variant": sub if kind == "single" else "Sealed", "product_type": kind,
                "tcgplayer_id": int(prod["productId"]), "category_id": int(group["categoryId"]), "group_id": int(group["groupId"]),
                "listing_url": prod.get("url") or "", "image_url": prod.get("imageUrl") or "",
                "market": pr.get("marketPrice"), "low": pr.get("lowPrice"), "mid": pr.get("midPrice"),
            })
    return rows


def price_rows(prices, day, wanted=None):
    """Rows of one price file as (date, card_id, market, low, mid); wanted limits it to those card ids."""
    out = []
    for pr in prices:
        if pr.get("productId") is None:
            continue
        cid = card_id(pr["productId"], pr.get("subTypeName") or "Normal")
        if wanted is None or cid in wanted:
            out.append((day, cid, pr.get("marketPrice"), pr.get("lowPrice"), pr.get("midPrice")))
    return out


# ---------------------------------------------------------------- what is kept on disk
class Store:
    """--data folder: state.json, cards.csv, catalog/<category>/<group>.json, prices/YYYY-MM.csv.gz"""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "prices").mkdir(parents=True, exist_ok=True)
        (self.root / "catalog").mkdir(exist_ok=True)
        f = self.root / "state.json"
        self.state = json.loads(f.read_text()) if f.exists() else {}
        self.state.setdefault("archives_done", [])
        self.state.setdefault("days_synced", [])
        self.state.setdefault("group_modified", {})

    def save(self):
        (self.root / "state.json").write_text(json.dumps(self.state, indent=1, sort_keys=True))

    def products(self, cat, group):
        f = self.root / "catalog" / str(cat) / f"{group}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def save_products(self, cat, group, products):
        f = self.root / "catalog" / str(cat) / f"{group}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        keep = ("productId", "name", "cleanName", "imageUrl", "url", "extendedData")
        slim = [{**{k: p.get(k) for k in keep if k != "extendedData"},
                 "extendedData": [e for e in p.get("extendedData") or [] if e.get("name") in ("Number", "Rarity")]} for p in products]
        f.write_text(json.dumps(slim, separators=(",", ":")))

    def add_prices(self, rows):
        if not rows:
            return
        new = pd.DataFrame(rows, columns=PRICE_COLS)
        for month, part in new.groupby(new["date"].str[:7]):
            f = self.root / "prices" / f"{month}.csv.gz"
            if f.exists():
                part = pd.concat([pd.read_csv(f, dtype={"date": str, "card_id": str}), part])
            part = part.drop_duplicates(["date", "card_id"], keep="last").sort_values(["date", "card_id"])
            buf = io.StringIO(); part.to_csv(buf, index=False)
            with gzip.GzipFile(f, "wb", mtime=0) as z:           # mtime=0 keeps the file identical when the data is
                z.write(buf.getvalue().encode())

    def prices(self, since=None):
        files = sorted((self.root / "prices").glob("*.csv.gz"))
        if since:
            files = [f for f in files if f.name[:7] >= since[:7]]
        if not files:
            return pd.DataFrame(columns=PRICE_COLS)
        p = pd.concat([pd.read_csv(f, dtype={"date": str, "card_id": str}) for f in files])
        return p[p["date"] >= since] if since else p

    def cards(self):
        f = self.root / "cards.csv"
        return pd.read_csv(f, dtype={"card_id": str}).fillna({"subject": "", "number": "", "rarity": ""}) if f.exists() else None


def _category_ids(client, games):
    cats = client.results("/tcgplayer/categories")
    by_name = {}
    for c in cats:
        for k in ("name", "displayName"):
            by_name.setdefault(str(c.get(k) or "").strip().lower(), c["categoryId"])
    out = {}
    for g in games:
        if g not in GAMES:
            raise ValueError(f"unknown game {g!r}; known: {', '.join(GAMES)}")
        hit = next((by_name[n] for n in GAMES[g][0] if n in by_name), None)
        if hit is None:
            near = sorted(n for n in by_name if any(w in n for w in g.split("_")))
            raise RuntimeError(f"TCGCSV has no category named like {GAMES[g][0]}; closest names there: {near or sorted(by_name)[:40]}")
        out[g] = hit
    return out


def data_day(stamp):
    """The calendar day a TCGCSV build belongs to, from last-updated.txt."""
    m = re.search(r"\d{4}-\d{2}-\d{2}", stamp or "")
    return m.group(0) if m else datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sync_catalog(client, store, games, top=1000, sealed_top=None, min_price=5.0, max_groups=None, log=print):
    """Fetch today's catalog and prices, choose which assets to follow, and record today's prices for them.

    Per game: the `top` most valuable singles and the `sealed_top` most valuable sealed products with a market
    price of at least min_price. Assets followed on an earlier day stay followed."""
    stamp = client.text("/last-updated.txt").strip()
    if stamp == store.state.get("last_updated") and store.cards() is not None:
        log(f"TCGCSV has not changed since {stamp}; nothing fetched")
        return False
    day = data_day(stamp)
    sealed_top = max(1, top // 4) if sealed_top is None else sealed_top
    rows = []
    for game, cat in _category_ids(client, games).items():
        groups = client.results(f"/tcgplayer/{cat}/groups")
        groups = groups[:max_groups] if max_groups else groups
        log(f"{GAMES[game][1]}: {len(groups)} sets")
        for g in groups:
            key = f"{cat}/{g['groupId']}"
            products = store.products(cat, g["groupId"])
            if products is None or store.state["group_modified"].get(key) != g.get("modifiedOn"):
                products = client.results(f"/tcgplayer/{cat}/{g['groupId']}/products")
                store.save_products(cat, g["groupId"], products)
                store.state["group_modified"][key] = g.get("modifiedOn")
            prices = client.results(f"/tcgplayer/{cat}/{g['groupId']}/prices")
            rows += assets_from(products, prices, g, GAMES[game][1])
    allrows = pd.DataFrame(rows)
    if allrows.empty:
        raise RuntimeError("TCGCSV returned no priced products")
    allrows = allrows.drop_duplicates("card_id")
    ok = allrows[allrows["market"] >= min_price]
    single = ok[ok["product_type"] == "single"].sort_values("market", ascending=False).groupby("game").head(top)
    sealed = ok[ok["product_type"] != "single"].sort_values("market", ascending=False).groupby("game").head(sealed_top)
    chosen = pd.concat([single, sealed])
    before = store.cards()
    if before is not None:                     # keep following what was followed, with today's catalog details
        kept = allrows[allrows["card_id"].isin(set(before["card_id"]) - set(chosen["card_id"]))]
        gone = before[~before["card_id"].isin(set(allrows["card_id"]))]
        chosen = pd.concat([chosen, kept, gone])
    chosen.drop(columns=["market", "low", "mid"], errors="ignore").sort_values("card_id").to_csv(store.root / "cards.csv", index=False)
    today = allrows[allrows["card_id"].isin(set(chosen["card_id"]))]
    store.add_prices([(day, r.card_id, r.market, r.low, r.mid) for r in today.itertuples()])
    store.state["last_updated"] = stamp
    store.state["days_synced"] = sorted(set(store.state["days_synced"]) | {day})
    store.save()
    log(f"following {len(chosen)} assets ({int((chosen.product_type != 'single').sum())} sealed); {client.requests} requests so far")
    return True


def read_archive(path, day, groups, wanted):
    """Price rows for our assets from one day's archive. groups: {(category_id, group_id)} to open."""
    import tempfile
    import py7zr
    want = {f"{day}/{c}/{g}/prices" for c, g in groups}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        with py7zr.SevenZipFile(path, "r") as z:
            targets = [n for n in z.getnames() if n in want]
            if targets:
                z.extract(path=tmp, targets=targets)
        for t in targets:
            try:
                rows += price_rows(json.loads((Path(tmp) / t).read_text()).get("results") or [], day, wanted)
            except (ValueError, OSError):
                continue
    return rows


def backfill(client, store, days=120, log=print):
    """Fill in past days from the daily price archive. Each archive is downloaded once, ever."""
    cards = store.cards()
    if cards is None or cards.empty:
        return 0
    groups = set(zip(cards["category_id"].astype(int), cards["group_id"].astype(int)))
    wanted = set(cards["card_id"])
    done = set(store.state["archives_done"]) | set(store.state["days_synced"])
    end = date.fromisoformat(max(store.state["days_synced"])) if store.state["days_synced"] else date.today()
    todo = [d for d in (end - timedelta(days=i) for i in range(1, days + 1)) if d >= ARCHIVE_START and d.isoformat() not in done]
    got = 0
    tmp = store.root / "archive.tmp.7z"
    left = 0
    for n, d in enumerate(sorted(todo, reverse=True)):        # newest first, so a run that is cut short has no gap before today
        day = d.isoformat()
        try:
            ok = client.download(f"/archive/tcgplayer/prices-{day}.ppmd.7z", tmp)
            if ok is None:                                    # rate limited even after waiting: keep what we have, the next
                left = len(todo) - n                          # sync picks up from here
                log(f"TCGCSV asked us to slow down; {left} past days left for the next sync")
                break
            if ok:
                store.add_prices(read_archive(tmp, day, groups, wanted))
                got += 1
            store.state["archives_done"].append(day)          # a missing day is remembered too, so it is not asked for again
        finally:
            tmp.unlink(missing_ok=True)
        store.save()
        if got and got % 20 == 0:
            log(f"  {got} past days read")
    store.state["archives_done"] = sorted(set(store.state["archives_done"]))
    store.save()
    log(f"backfilled {got} past days ({len(todo) - got - left} had no archive)")
    return got


def price_history(store, days=120):
    """The long price table the pipeline takes: one row per asset per day, with the asset's details."""
    cards = store.cards()
    if cards is None:
        raise RuntimeError("nothing synced yet")
    last = max(store.state["days_synced"] + store.state["archives_done"])
    since = (date.fromisoformat(last) - timedelta(days=days)).isoformat()
    p = store.prices(since)
    p = p[p["card_id"].isin(set(cards["card_id"]))].dropna(subset=["market"])
    p = p.rename(columns={"market": "price", "low": "low_price", "mid": "mid_price"})
    meta = ["card_id", "name", "game", "set_code", "rarity", "subject", "variant", "product_type", "listing_url", "image_url", "tcgplayer_id"]
    return p.merge(cards[meta], on="card_id")


def sync(data_dir, games=("magic", "pokemon", "one_piece"), top=1000, sealed_top=None, min_price=5.0, days=120,
         do_backfill=True, max_groups=None, client=None, log=print):
    """Everything: today's catalog and prices, the one-time backfill, and the tables for the pipeline."""
    from .ingest import from_price_history
    client, store = client or Client(), Store(data_dir)
    sync_catalog(client, store, games, top, sealed_top, min_price, max_groups, log)
    if do_backfill:
        backfill(client, store, days, log)
    hist = price_history(store, days)
    log(f"{hist.card_id.nunique()} assets, {hist.date.nunique()} days of prices, {client.requests} requests to TCGCSV")
    return from_price_history(hist), {"name": "TCGplayer prices via TCGCSV", "url": "https://tcgcsv.com",
                                      "as_of": max(hist["date"]) if len(hist) else None, "updated": "daily"}
