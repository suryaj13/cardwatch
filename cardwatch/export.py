"""Save the web app with a frozen copy of the data, so it can be opened or hosted without the server.

    cardwatch export-ui out_dir --db market.db

Writes out_dir/index.html and out_dir/snapshot.json. The page reads snapshot.json when it finds one next to it.
Buyer and seller ids are never written. The page grades a collection itself, in the browser, from the scores in
the snapshot (a port of portfolio.py inside index.html, held to the Python by tests/test_web_grade.py).
"""
import json
import random
import shutil
from pathlib import Path

PRIVATE = ("buyer_id", "seller_id")


def _round(v):
    return None if v is None or v != v else round(float(v), 2)


def export_snapshot(db_path, out_dir, sample_holdings=25, seed=1):
    from fastapi.testclient import TestClient
    from .api import WEB, create_app
    c = TestClient(create_app(db_path))
    get = lambda path: c.get(path).json()
    snap = {}
    for path in ("/health", "/games", "/scorecard", "/methodology", "/positions", "/trades", "/callouts", "/backtest", "/setups"):
        r = c.get(path)
        if r.status_code == 200:
            snap[path] = r.json()
    cards = get("/cards?limit=500&offset=0")
    snap["/cards?limit=500&offset=0"] = cards
    snap["/pump?min_score=0&limit=500"] = get("/pump?min_score=0&limit=500")
    if "/backtest" in snap:                      # the page reads the summary only
        snap["/backtest"].pop("components", None)
    for card in cards:
        cid = card["card_id"]
        d = get(f"/cards/{cid}")
        snap[f"/cards/{cid}"] = {"signals": d.get("signals"), "spikes": d.get("spikes")}
        h = get(f"/cards/{cid}/history")
        snap[f"/cards/{cid}/history"] = {"date": [r["date"] for r in h], "clean": [_round(r["clean_price"]) for r in h],
                                         "shown": [_round(r["naive_price"]) for r in h], "ask": [_round(r["low_ask"]) for r in h]}
        snap[f"/cards/{cid}/holdouts"] = [{k: r[k] for k in ("date", "price", "qty", "held_reason")}
                                          for r in get(f"/cards/{cid}/holdouts")[:40]]
    rng = random.Random(seed)
    picks = rng.sample(cards, min(sample_holdings, len(cards)))
    rows = ["card_id,qty,cost"] + [f"{p['card_id']},{rng.randint(1, 5)},{p['clean_price'] * rng.uniform(0.6, 1.2):.2f}" for p in picks]
    rep = c.post("/portfolios?name=Sample%20collection", content="\n".join(rows))
    if rep.status_code == 200:
        rep = rep.json()
        c.delete(f"/portfolios/{rep['portfolio_id']}")
        rep["portfolio_id"] = "sample"           # the real id is random; a fixed one keeps the export reproducible
        snap["/portfolios/sample"] = rep
    from .portfolio import web_config
    snap["/portfolio-config"] = web_config()     # lets the page grade a collection in the browser
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WEB / "index.html", out / "index.html")
    text = json.dumps(snap, separators=(",", ":"))
    assert not any(f'"{k}"' in text for k in PRIVATE)
    (out / "snapshot.json").write_text(text)
    return {"assets": len(cards), "bytes": len(text), "dir": str(out)}
