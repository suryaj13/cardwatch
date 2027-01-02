"""Read-only JSON API over the computed tables. This is what a UI talks to.

  GET /                                the web app (cardquant/web/index.html)
  GET /health
  GET /games                           the games in the data, with card counts and each game's profile
  GET /filters?game=                   values available for the set, rarity, subject and variant filters

Card filters accepted by /cards, /screen, /callouts and /rankings (all optional):
  game=one_piece|magic|pokemon|sports   set_code=   rarity=   subject=   variant=   rookie=true   serial=true
  product_type=single|pack|box|case|sealed   (sealed = anything that is not a single)

  GET /cards?q=&sort=overall&order=desc&limit=50&offset=0
  GET /cards/{card_id}                 score, sub-scores, components, flags, spikes
  GET /cards/{card_id}/history         daily clean vs naive price and supply
  GET /cards/{card_id}/holdouts        sales left out of the clean price, with reasons
  GET /spikes?label=&limit=100
  GET /rankings/easiest-to-move?limit=25
  GET /cards/{card_id}/score-history   weekly score and sub-scores
  GET /screen?min_overall=&min_price=&max_price=&min_deck_share=&max_event_risk=&max_days_to_sell=
              &min_cost_to_move=&rising_chatter=&no_manufactured_spikes=&sort=overall&limit=50
                                       shortlist cards that pass every filter, each with its case
  GET /callouts?min_price=20&max_price=300&kind=&limit=50
                                       cards that look fishy, speculative or thin, with evidence
  GET /alerts?limit=100                suspicious sales, whether or not they moved the price
  GET /scorecard                       track record, plus the check of whether the score predicts anything
  GET /methodology                     weights, component descriptions and grade bands
  GET /pump?game=&label=pumped|frothy|clean&min_score=35     cards whose price looks pushed, with reasons
  GET /positions?game=                 cards the model would buy today: setups, evidence, entry price
  GET /setups                          each setup's record in the backtest and whether it is working
  GET /trades?card_id=&setup=&game=&status=open|closed       every simulated position, entry to exit
  GET /tuning                          tuned weights in use and the log of every tuning pass
  GET /backtest                        walk-forward results: IC, score bands, basket, per-game, per-component
  GET /cards/{card_id}/backtest        this card's past scores next to what its price did afterwards

Collections (the id returned by POST is the only key to a collection; treat it like a password):
  POST   /portfolios?name=             body = the CSV exported from a collection app; returns id + graded report
  GET    /portfolios/{id}              the collection graded against today's scores
  PUT    /portfolios/{id}              replace the holdings with a fresh export
  DELETE /portfolios/{id}
"""
import json
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from . import store
from .callouts import build_callouts
from .games import PROFILES, describe, game_key, image_for, links_for
from .portfolio import grade_csv, grade_portfolio, new_id
from .score import methodology

SORTABLE = {"overall", "hard_to_move", "demand_is_real", "easy_to_sell", "price_is_steady", "cost_to_move", "clean_price",
            "event_risk", "score_confidence", "n_listings", "days_to_sell", "percentile", "reasons_for", "reasons_against"}
HISTORY_COLS = ["date", "clean_price", "naive_price", "market", "confidence", "low_ask", "n_listings", "n_sellers",
                "top_seller_share", "top3_seller_share", "cost_to_move", "next_copy_premium", "settled_qty", "buylist",
                "mentions", "unique_authors", "tone", "deck_share", "graded_total"]


def _loads(text):
    """json.loads, with NaN and Infinity read as missing: a stored score part can be undefined, and JSON has no NaN."""
    return json.loads(text, parse_constant=lambda _: None)


def _records(df):
    return _loads(df.to_json(orient="records"))


def _score_row(r):
    r["components"] = _loads(r["components"])
    r["flags"] = _loads(r["flags"])
    r["metrics"] = _loads(r["metrics"])
    r["case"] = _loads(r["case"])
    r["links"] = links_for(r)
    r["image"] = image_for(r)
    return r


def _signal_rows(df):
    out = _records(df)
    for r in out:
        for k in ("pump_reasons", "setups", "blockers"):
            r[k] = _loads(r[k])
        r["passes_filters"] = bool(r["passes_filters"]); r["would_buy"] = bool(r["would_buy"])
    return out


SIG = ("SELECT g.*, c.name, c.game, c.game_key, c.set_code, c.subject, c.variant, c.product_type, s.grade, s.clean_price, s.verdict "
       "FROM signals g JOIN cards c USING (card_id) JOIN scores s USING (card_id) WHERE 1=1")


def _card_where(game="", set_code="", rarity="", subject="", variant="", rookie=False, serial=False, product_type=""):
    """SQL conditions and parameters for the shared card filters. Columns come from the cards table."""
    sql, params = [], []
    if game:
        sql.append("c.game_key = ?"); params.append(game_key(game))
    for col, val in (("set_code", set_code), ("rarity", rarity), ("subject", subject), ("variant", variant)):
        if val:
            sql.append(f"c.{col} = ? COLLATE NOCASE"); params.append(val)
    if product_type:
        if product_type == "sealed":
            sql.append("c.product_type != 'single'")
        else:
            sql.append("c.product_type = ?"); params.append(product_type.lower())
    if rookie:
        sql.append("c.rookie = 1")
    if serial:
        sql.append("c.print_run IS NOT NULL")
    return (" AND " + " AND ".join(sql) if sql else ""), params


JOIN = "SELECT * FROM scores s JOIN cards c USING (card_id) WHERE 1=1"


WEB = Path(__file__).parent / "web"


def create_app(db_path):
    app = FastAPI(title="cardquant", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["*"])

    def con():
        return store.connect(db_path)

    @app.get("/", include_in_schema=False)
    def ui():
        """The web app. It reads the JSON endpoints below."""
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health():
        c = con()
        try:
            card = store.load_meta(c, "scorecard") or {}
            return {"ok": store.has(c, "scores"), "scorecard_asof": card.get("asof"), "price_only": bool(card.get("price_only")),
                    "simulated": bool(card.get("vs_ground_truth")) or bool((store.load_meta(c, "data_source") or {}).get("simulated")),
                    "source": store.load_meta(c, "data_source")}
        finally:
            c.close()

    @app.get("/games")
    def games():
        c = con()
        try:
            counts = dict(c.execute("SELECT game_key, COUNT(*) FROM cards GROUP BY game_key").fetchall()) if store.has(c, "scores") else {}
        finally:
            c.close()
        return [{**g, "cards": counts.get(g["key"], 0)} for g in describe()]

    @app.get("/filters")
    def filters(game: str = ""):
        where, params = _card_where(game)
        c = con()
        try:
            out = {col: [r[0] for r in c.execute(f"SELECT DISTINCT {col} FROM cards c WHERE {col} != ''{where} ORDER BY 1", params)]
                   for col in ("set_code", "rarity", "subject", "variant", "product_type")}
        finally:
            c.close()
        return out

    @app.get("/cards")
    def cards(q: str = "", sort: str = "overall", order: str = "desc",
              limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
              game: str = "", set_code: str = "", rarity: str = "", subject: str = "", variant: str = "",
              rookie: bool = False, serial: bool = False, product_type: str = ""):
        if sort not in SORTABLE:
            raise HTTPException(400, f"sort must be one of {sorted(SORTABLE)}")
        direction = "ASC" if order.lower() == "asc" else "DESC"
        where, params = _card_where(game, set_code, rarity, subject, variant, rookie, serial, product_type)
        c = con()
        try:
            df = store.query(c, f"{JOIN} AND (c.name LIKE ? OR c.card_id LIKE ? OR c.subject LIKE ?){where} "
                                f"ORDER BY {sort} {direction} LIMIT ? OFFSET ?",
                             (f"%{q}%", f"%{q}%", f"%{q}%", *params, limit, offset)) if store.has(c, "scores") else None
        finally:
            c.close()
        if df is None:
            raise HTTPException(503, "no scores yet; run the pipeline")
        return [_score_row(r) for r in _records(df)]

    @app.get("/cards/{card_id}")
    def card(card_id: str):
        c = con()
        try:
            meta = store.load(c, "cards", "WHERE card_id=?", (card_id,))
            if meta.empty:
                raise HTTPException(404, "unknown card")
            sc = store.load(c, "scores", "WHERE card_id=?", (card_id,))
            sp = store.load(c, "spikes", "WHERE card_id=? ORDER BY date DESC", (card_id,))
            sig = store.load(c, "signals", "WHERE card_id=?", (card_id,))
        finally:
            c.close()
        out = _records(meta)[0]
        out["score"] = _score_row(_records(sc)[0]) if len(sc) else None
        out["signals"] = (_signal_rows(sig) or [None])[0]
        out["spikes"] = _records(sp)
        return out

    @app.get("/cards/{card_id}/history")
    def history(card_id: str, days: int = Query(180, ge=1, le=2000)):
        c = con()
        try:
            df = store.load(c, "daily", "WHERE card_id=? ORDER BY date DESC LIMIT ?", (card_id, days))
        finally:
            c.close()
        if df.empty:
            raise HTTPException(404, "unknown card")
        return _records(df[HISTORY_COLS].iloc[::-1])

    @app.get("/cards/{card_id}/holdouts")
    def holdouts(card_id: str):
        c = con()
        try:
            df = store.load(c, "sales_marked", "WHERE card_id=? AND held_reason != '' ORDER BY date DESC", (card_id,))
        finally:
            c.close()
        return _records(df)

    @app.get("/cards/{card_id}/score-history")
    def score_history(card_id: str):
        c = con()
        try:
            df = store.load(c, "score_history", "WHERE card_id=? ORDER BY asof", (card_id,))
        finally:
            c.close()
        if df.empty:
            raise HTTPException(404, "unknown card")
        return _records(df)

    @app.get("/screen")
    def screen(min_overall: float = 0, min_price: float = 0, max_price: float = 1e12, min_deck_share: float = 0,
               max_event_risk: float = 1, max_days_to_sell: float = 1e12, min_cost_to_move: float = 0,
               rising_chatter: bool = False, no_manufactured_spikes: bool = False, max_print_run: float = 0,
               game: str = "", set_code: str = "", rarity: str = "", subject: str = "", variant: str = "",
               rookie: bool = False, serial: bool = False, product_type: str = "",
               sort: str = "overall", limit: int = Query(50, ge=1, le=500)):
        if sort not in SORTABLE:
            raise HTTPException(400, f"sort must be one of {sorted(SORTABLE)}")
        where, params = _card_where(game, set_code, rarity, subject, variant, rookie, serial, product_type)
        c = con()
        try:
            df = store.query(c, f"{JOIN} AND overall >= ? AND clean_price BETWEEN ? AND ? AND event_risk <= ? "
                                f"AND cost_to_move >= ?{where} ORDER BY {sort} DESC",
                             (min_overall, min_price, max_price, max_event_risk, min_cost_to_move, *params))
        finally:
            c.close()
        out = []
        for r in _records(df):
            r = _score_row(r); m = r["metrics"]
            if (m.get("deck_share") or 0) < min_deck_share:
                continue
            if max_days_to_sell < 1e12 and (r["days_to_sell"] is None or r["days_to_sell"] > max_days_to_sell):
                continue
            if rising_chatter and (m.get("mention_trend_30d") or 0) < 0.25:
                continue
            if no_manufactured_spikes and m.get("manufactured_spikes"):
                continue
            if max_print_run and not (m.get("print_run") and m["print_run"] <= max_print_run):
                continue
            out.append(r)
            if len(out) >= limit:
                break
        return out

    @app.get("/callouts")
    def callouts(min_price: float | None = None, max_price: float | None = None, kind: str = "", game: str = "",
                 set_code: str = "", subject: str = "", variant: str = "", limit: int = Query(50, ge=1, le=500)):
        c = con()
        try:
            if not store.has(c, "scores"):
                raise HTTPException(503, "no scores yet; run the pipeline")
            res = build_callouts(store.load(c, "scores"), store.load(c, "spikes"), store.load(c, "alerts"),
                                 store.load(c, "cards"), min_price, max_price, game=game_key(game) if game else None)
        finally:
            c.close()
        keep = lambda x: ((not kind or x["kind"] == kind) and (not set_code or (x["set_code"] or "").lower() == set_code.lower())
                          and (not subject or (x["subject"] or "").lower() == subject.lower())
                          and (not variant or (x["variant"] or "").lower() == variant.lower()))
        return [x for x in res if keep(x)][:limit]

    @app.get("/alerts")
    def alerts(card_id: str = "", game: str = "", limit: int = Query(100, ge=1, le=1000)):
        where, params = _card_where(game)
        c = con()
        try:
            df = store.query(c, "SELECT a.*, c.name, c.game FROM alerts a JOIN cards c USING (card_id) WHERE (? = '' OR a.card_id = ?)"
                                f"{where} ORDER BY a.date DESC, a.times_clean DESC LIMIT ?", (card_id, card_id, *params, limit)) \
                if store.has(c, "alerts") else pd.DataFrame()
        finally:
            c.close()
        return _records(df)

    @app.get("/pump")
    def pump(game: str = "", label: str = "", min_score: float = 35, set_code: str = "", subject: str = "",
             variant: str = "", product_type: str = "", limit: int = Query(50, ge=1, le=20000)):
        where, params = _card_where(game, set_code, "", subject, variant, product_type=product_type)
        c = con()
        try:
            df = store.query(c, f"{SIG} AND g.pump_score >= ? AND (? = '' OR g.pump_label = ?){where} "
                                "ORDER BY g.pump_score DESC LIMIT ?", (min_score, label, label, *params, limit))
        finally:
            c.close()
        return _signal_rows(df)

    @app.get("/positions")
    def positions(game: str = "", set_code: str = "", subject: str = "", variant: str = "", product_type: str = ""):
        where, params = _card_where(game, set_code, "", subject, variant, product_type=product_type)
        c = con()
        try:
            df = store.query(c, f"{SIG} AND g.would_buy = 1{where} ORDER BY g.n_setups DESC, g.quality DESC", params)
            status = store.load_meta(c, "setup_status", {})
        finally:
            c.close()
        rows = _signal_rows(df)
        for r in rows:
            r["setup_status"] = {k: status.get(k, {}).get("status", "untested") for k in r["setups"]}
        return {"would_buy": rows, "setups_tested": bool(status),
                "note": "Setups are hypotheses graded by the backtest. Not advice to buy or sell."}

    @app.get("/setups")
    def setups():
        c = con()
        try:
            bt = store.load_meta(c, "backtest")
        finally:
            c.close()
        if bt is None:
            raise HTTPException(503, "no backtest yet; run `cardquant backtest --db ...`")
        return bt["trading"]

    @app.get("/trades")
    def trades(card_id: str = "", setup: str = "", game: str = "", status: str = "", limit: int = Query(200, ge=1, le=5000)):
        c = con()
        try:
            df = store.query(c, "SELECT t.*, c.name, c.game FROM trades t JOIN cards c USING (card_id) WHERE (? = '' OR t.card_id = ?) "
                                "AND (? = '' OR t.game_key = ?) AND (? = '' OR t.status = ?) AND (? = '' OR t.setups LIKE ?) "
                                "ORDER BY t.entry_date DESC LIMIT ?",
                             (card_id, card_id, game and game_key(game), game and game_key(game), status, status,
                              setup, f'%"{setup}"%', limit)) if store.has(c, "trades") else pd.DataFrame()
        finally:
            c.close()
        out = _records(df)
        for r in out:
            r["setups"] = _loads(r["setups"])
        return out

    @app.get("/tuning")
    def tuning():
        c = con()
        try:
            return {"tuned_weights": store.load_meta(c, "tuned_weights") or {}, "log": store.load_meta(c, "tuning_log", [])}
        finally:
            c.close()

    @app.get("/backtest")
    def backtest():
        c = con()
        try:
            res = store.load_meta(c, "backtest")
        finally:
            c.close()
        if res is None:
            raise HTTPException(503, "no backtest yet; run `cardquant backtest --db ...`")
        return res

    @app.get("/creators")
    def creators():
        """The YouTube channels that are followed, how the assets they named did afterwards, and what they named lately."""
        from .creators import report
        c = con()
        try:
            chans = store.load_meta(c, "youtube_channels")
            if not chans or not store.has(c, "posts") or not store.has(c, "daily"):
                raise HTTPException(503, "no channels followed yet; add [youtube] channels to the sentiment config and run `cardquant sentiment`")
            return report(store.load(c, "posts"), store.load(c, "daily"), store.load(c, "cards"), chans,
                          store.load(c, "scores") if store.has(c, "scores") else None,
                          store.load(c, "signals") if store.has(c, "signals") else None)
        finally:
            c.close()

    @app.get("/cards/{card_id}/backtest")
    def card_backtest(card_id: str):
        c = con()
        try:
            df = store.load(c, "backtest_panel", "WHERE card_id=? ORDER BY asof", (card_id,))
        finally:
            c.close()
        return _records(df)

    @app.get("/methodology")
    def method():
        return methodology()

    @app.get("/spikes")
    def spikes(label: str = "", game: str = "", limit: int = Query(100, ge=1, le=1000)):
        where, params = _card_where(game)
        c = con()
        try:
            df = store.query(c, "SELECT sp.*, c.name, c.game FROM spikes sp JOIN cards c USING (card_id) WHERE (? = '' OR sp.label = ?)"
                                f"{where} ORDER BY sp.date DESC LIMIT ?", (label, label, *params, limit)) \
                if store.has(c, "spikes") else pd.DataFrame()
        finally:
            c.close()
        return _records(df)

    @app.get("/rankings/easiest-to-move")
    def easiest(limit: int = Query(25, ge=1, le=200), min_price: float = 5.0, game: str = "", set_code: str = "",
                rarity: str = "", subject: str = "", variant: str = "", rookie: bool = False, serial: bool = False,
                product_type: str = ""):
        where, params = _card_where(game, set_code, rarity, subject, variant, rookie, serial, product_type)
        c = con()
        try:
            df = store.query(c, f"{JOIN} AND clean_price >= ?{where} ORDER BY cost_to_move ASC LIMIT ?", (min_price, *params, limit))
        finally:
            c.close()
        return [_score_row(r) for r in _records(df)]

    @app.get("/scorecard")
    def scorecard():
        c = con()
        try:
            return store.load_meta(c, "scorecard", {})
        finally:
            c.close()

    MAX_CSV = 2_000_000

    def _tables(c):
        if not store.has(c, "scores"):
            raise HTTPException(503, "no scores yet; run the pipeline")
        return store.load(c, "scores"), store.load(c, "cards")

    def _save(c, pid, name, matched, unmatched):
        c.execute("CREATE TABLE IF NOT EXISTS portfolios (portfolio_id TEXT PRIMARY KEY, name TEXT, created TEXT, unmatched TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS holdings (portfolio_id TEXT, card_id TEXT, qty REAL, cost_total REAL, condition TEXT)")
        c.execute("CREATE INDEX IF NOT EXISTS ix_holdings ON holdings (portfolio_id)")
        c.execute("INSERT OR REPLACE INTO portfolios VALUES (?, ?, COALESCE((SELECT created FROM portfolios WHERE portfolio_id=?), datetime('now')), ?)",
                  (pid, name, pid, json.dumps(unmatched)))
        c.execute("DELETE FROM holdings WHERE portfolio_id=?", (pid,))
        c.executemany("INSERT INTO holdings VALUES (?, ?, ?, ?, ?)",
                      [(pid, r.card_id, float(r.qty), None if r.cost_total != r.cost_total else float(r.cost_total), r.condition)
                       for r in matched.itertuples()])
        c.commit()

    async def _import(request, pid, name):
        body = await request.body()
        if not body or len(body) > MAX_CSV:
            raise HTTPException(400, "send the exported CSV as the request body (2 MB at most)")
        c = con()
        try:
            scores, cards_ = _tables(c)
            try:
                report, matched = grade_csv(body.decode("utf-8-sig", errors="replace"), scores, cards_)
            except Exception as e:
                raise HTTPException(400, f"could not read that CSV: {e}")
            _save(c, pid, name, matched, report["unmatched"])
        finally:
            c.close()
        return {"portfolio_id": pid, "name": name, **report}

    @app.post("/portfolios")
    async def create_portfolio(request: Request, name: str = "My collection"):
        return await _import(request, new_id(), name)

    @app.put("/portfolios/{pid}")
    async def replace_portfolio(pid: str, request: Request, name: str = "My collection"):
        c = con()
        try:
            known = store.has(c, "portfolios") and c.execute("SELECT 1 FROM portfolios WHERE portfolio_id=?", (pid,)).fetchone()
        finally:
            c.close()
        if not known:
            raise HTTPException(404, "unknown collection")
        return await _import(request, pid, name)

    @app.get("/portfolios/{pid}")
    def get_portfolio(pid: str):
        c = con()
        try:
            row = c.execute("SELECT name, created, unmatched FROM portfolios WHERE portfolio_id=?", (pid,)).fetchone() \
                if store.has(c, "portfolios") else None
            if not row:
                raise HTTPException(404, "unknown collection")
            scores, cards_ = _tables(c)
            matched = pd.read_sql("SELECT card_id, qty, cost_total, condition FROM holdings WHERE portfolio_id=?", c, params=(pid,))
        finally:
            c.close()
        matched["cost_total"] = pd.to_numeric(matched["cost_total"], errors="coerce")
        return {"portfolio_id": pid, "name": row[0], "created": row[1],
                **grade_portfolio(matched, scores, cards_, _loads(row[2]))}

    @app.delete("/portfolios/{pid}")
    def delete_portfolio(pid: str):
        c = con()
        try:
            if store.has(c, "portfolios"):
                c.execute("DELETE FROM holdings WHERE portfolio_id=?", (pid,))
                c.execute("DELETE FROM portfolios WHERE portfolio_id=?", (pid,))
                c.commit()
        finally:
            c.close()
        return {"deleted": pid}

    return app
