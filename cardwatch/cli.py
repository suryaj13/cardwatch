"""Command line.

  cardwatch demo                       simulate a market, run everything, print a summary
  cardwatch simulate --db market.db    write a synthetic market to a database
  cardwatch ingest DIR --db market.db  load real data from CSVs (see cardwatch/ingest.py)
  cardwatch run --db market.db         compute prices, spikes, scores and the scorecard
  cardwatch serve --db market.db       start the JSON API on http://127.0.0.1:8000
  cardwatch portfolio my.csv --db market.db    grade a collection exported from Collectr or similar
  cardwatch backtest --db market.db    walk-forward test of the score against what prices did next
  cardwatch ingest-prices prices.csv --db market.db     load a plain price history (card_id,date,price,...)
  cardwatch ingest-prices AllPrices.json --mtgjson --db market.db
  cardwatch callouts --db market.db --min-price 20 --max-price 300 --md callouts.md
                                       scan a price band and call out fishy, speculative and thin cards
  cardwatch sample-collection out.csv --db market.db   write an example collection CSV to try it with
"""
import argparse
import json
from . import store
from .ingest import load_dir
from .pipeline import run_db
from .simulate import simulate


def _write(db, tables):
    con = store.connect(db)
    for name, df in tables.items():
        store.save(con, name, df)
    con.close()


def _summary(res):
    sc, card = res["scores"], res["scorecard"]
    print(f"{card['cards']} cards, {card['days']} days, as of {card['asof']}; {card['spikes_total']} spikes found")
    print("\nTrack record (share of each spike gone 30 days later):")
    for label, v in card["by_label"].items():
        print(f"  {label:<13} labelled {v['labelled']:>3}   median giveback {v['median_giveback']}   "
              f"gave back half or more {v['share_gave_back_half']}")
    if "vs_ground_truth" in card:
        g = card["vs_ground_truth"]
        print(f"\nAgainst injected events ({g['note']}):")
        print(f"  precision {g['precision']}   recall {g['recall']}   real demand wrongly flagged {g['real_demand_wrongly_flagged']}")
        for k, v in g["by_kind"].items():
            print(f"  {k:<9} events {v['events']:>3}   flagged manufactured {v['flagged_manufactured']:>3}   labelled organic {v['labelled_organic']:>3}")
    v = card.get("score_validation", {})
    if v.get("bands"):
        print(f"\nDoes the score predict anything? {v['observations']} card-days scored on {len(v['scored_on'])} past dates, then watched {v['horizon_days']} days:")
        print("  band  score range     biggest price swing   any spike   manufactured spike")
        for b in v["bands"]:
            lo, hi = b["score_range"]
            print(f"  {b['band']}     {lo:>5.1f} - {hi:<5.1f}   {b['median_biggest_swing']:>8.1%}             {b['share_with_spike']:>5.0%}       {b['share_manufactured']:>5.0%}")
        print(f"  rank correlation, score vs size of swing: {v['rank_correlation']}")
    print(f"\ngames: {card.get('games')}")
    print(f"{len(res['alerts'])} suspicious-sale alerts; grades: {sc.grade.value_counts().sort_index().to_dict()}")
    cols = ["card_id", "grade", "overall", "hard_to_move", "demand_is_real", "easy_to_sell", "price_is_steady", "clean_price", "cost_to_move"]
    print("\nMost stable:");  print(sc.nlargest(5, "overall")[cols].to_string(index=False))
    print("\nCheapest to move (clean price $5+):")
    print(sc[sc.clean_price >= 5].nsmallest(5, "cost_to_move")[cols].to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cardwatch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "simulate"):
        p = sub.add_parser(name)
        p.add_argument("--db", default="market.db"); p.add_argument("--cards", type=int, default=200)
        p.add_argument("--days", type=int, default=150); p.add_argument("--seed", type=int, default=7)
        p.add_argument("--games", default="one_piece,magic,pokemon,sports")
    p = sub.add_parser("ingest"); p.add_argument("dir"); p.add_argument("--db", default="market.db")
    p = sub.add_parser("run"); p.add_argument("--db", default="market.db"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("serve"); p.add_argument("--db", default="market.db")
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("backtest"); p.add_argument("--db", default="market.db"); p.add_argument("--step", type=int, default=7)
    p.add_argument("--horizon", type=int, default=30); p.add_argument("--cost", type=float, default=0.15)
    p.add_argument("--min-history", type=int, default=45); p.add_argument("--json", action="store_true")
    p = sub.add_parser("ingest-prices"); p.add_argument("file"); p.add_argument("--db", default="market.db"); p.add_argument("--mtgjson", action="store_true")
    p = sub.add_parser("callouts"); p.add_argument("--db", default="market.db")
    p.add_argument("--min-price", type=float); p.add_argument("--max-price", type=float)
    p.add_argument("--game", default="", help="one_piece, magic, pokemon or sports; default all, each in its own price band")
    p.add_argument("--top", type=int, default=15); p.add_argument("--md"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("portfolio"); p.add_argument("csv"); p.add_argument("--db", default="market.db"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("sample-collection"); p.add_argument("out"); p.add_argument("--db", default="market.db")
    p.add_argument("--cards", type=int, default=25); p.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    if a.cmd in ("demo", "simulate"):
        _write(a.db, simulate(a.cards, a.days, a.seed, games=tuple(a.games.split(","))))
        print(f"wrote synthetic market to {a.db}")
        if a.cmd == "demo":
            _summary(run_db(a.db))
    elif a.cmd == "ingest":
        _write(a.db, load_dir(a.dir))
        print(f"loaded {a.dir} into {a.db}")
    elif a.cmd == "run":
        res = run_db(a.db)
        print(json.dumps(res["scorecard"], indent=2)) if a.json else _summary(res)
    elif a.cmd == "ingest-prices":
        import pandas as pd
        from .ingest import from_price_history, mtgjson_to_prices
        _write(a.db, from_price_history(mtgjson_to_prices(a.file) if a.mtgjson else pd.read_csv(a.file)))
        print(f"loaded price history from {a.file} into {a.db} (no listings: supply checks will be skipped)")
    elif a.cmd == "backtest":
        from .backtest import run_backtest
        con = store.connect(a.db)
        t = {n: store.load(con, n) for n in ("daily", "spikes", "calendar", "sales_marked", "cards")}
        if t["daily"].empty:
            raise SystemExit("run `cardwatch run` first")
        res, panel = run_backtest(t["daily"], t["spikes"], t["calendar"], t["sales_marked"], t["cards"],
                                  a.step, a.horizon, a.min_history, a.cost)
        res["simulated"] = store.has(con, "truth") and len(store.load(con, "truth")) > 0
        store.save(con, "backtest_panel", panel); store.save_meta(con, "backtest", res); con.close()
        if a.json or "bands" not in res:
            print(json.dumps(res, indent=2)); return
        print(f"Backtest: {res['rebalance_dates']} rebalance dates, {res['observations']} card-dates, "
              f"{res['first_date']} to {res['last_date']}, {res['horizon_days']}-day outcomes"
              + ("  [SIMULATED DATA]" if res["simulated"] else ""))
        print("\nDoes the score rank cards? (rank correlation; t-stat; share of dates pointing the right way)")
        print(f"  {'score':<16}{'vs drawdown':>26}{'vs price swing':>26}{'vs return':>26}")
        f = lambda x: "n/a".rjust(26) if not x else f"{x['ic']:+.3f}  t={x['t_stat']}  {x['right_way']:.0%}".rjust(26)
        for sname, v in res["ic"].items():
            print(f"  {sname:<16}{f(v['fwd_drawdown'])}{f(v['fwd_swing'])}{f(v['fwd_return'])}")
        print("\nScore bands (1 = lowest scores):")
        print("  band  scores         mean return   mean drawdown   manufactured spike after")
        for b in res["bands"]:
            print(f"  {b['band']}     {b['score_range'][0]:>5.1f}-{b['score_range'][1]:<5.1f}   {b['mean_return']:>+8.1%}      {b['mean_drawdown']:>6.1%}          {b['share_manufactured']:>5.0%}")
        bk = res.get("basket")
        if bk:
            print(f"\nHolding the top band, rebalanced every {bk['rebalance_days']} days over {len(bk['periods'])} periods:")
            print(f"  top band {bk['top_band_gross']:+.1%} before costs, {bk['top_band_net_of_costs']:+.1%} after "
                  f"{bk['cost_per_new_position']:.0%} per new position; all cards {bk['all_cards']:+.1%}")
        print("\nBy game (score vs drawdown; mean drawdown of bottom band vs top band):")
        for gk, v in res["by_game"].items():
            ic = v["ic_drawdown"]; dd = v["drawdown_bottom_vs_top"]
            print(f"  {gk:<10} IC {ic['ic'] if ic else 'n/a'}   " + (f"bottom {dd[0]:.1%} vs top {dd[1]:.1%}" if dd else ""))
        print("\nComponents tested alone (most protective first):")
        for cpt in res["components"][:8] + [None] + res["components"][-5:]:
            if cpt is None:
                print("  ..."); continue
            print(f"  {cpt['component']:<24}{cpt['sub_score']:<17} drawdown IC {cpt.get('ic_drawdown')}  swing IC {cpt.get('ic_swing')}  -> {cpt['verdict']}")
    elif a.cmd == "callouts":
        from .callouts import build_callouts, render_markdown
        con = store.connect(a.db)
        t = {n: store.load(con, n) for n in ("scores", "spikes", "alerts", "cards")}
        card = store.load_meta(con, "scorecard", {}); simulated = store.has(con, "truth") and len(store.load(con, "truth")) > 0
        con.close()
        from .games import game_key
        res = build_callouts(t["scores"], t["spikes"], t["alerts"], t["cards"], a.min_price, a.max_price,
                             game=game_key(a.game) if a.game else None)
        md = render_markdown(res, card, a.top, a.min_price, a.max_price, simulated)
        if a.md:
            open(a.md, "w").write(md); print(f"wrote {len(res)} callouts to {a.md}")
        print(json.dumps(res, indent=2) if a.json else md)
    elif a.cmd == "sample-collection":
        import numpy as np
        con = store.connect(a.db); cards = store.load(con, "cards"); sc = store.load(con, "scores"); con.close()
        rng = np.random.default_rng(a.seed)
        pick = cards.sample(min(a.cards, len(cards)), random_state=a.seed).merge(sc[["card_id", "clean_price"]], on="card_id")
        pick["Quantity"] = rng.integers(1, 6, len(pick))
        pick["Average Cost Paid"] = (pick["clean_price"] * rng.uniform(0.5, 1.3, len(pick))).round(2).map("${:,.2f}".format)
        pick.rename(columns={"name": "Product Name", "set_code": "Set", "game": "Category"})[["Product Name", "Category", "Set", "Quantity", "Average Cost Paid"]].to_csv(a.out, index=False)
        print(f"wrote {len(pick)} holdings to {a.out}")
    elif a.cmd == "portfolio":
        from .portfolio import grade_csv
        con = store.connect(a.db); sc = store.load(con, "scores"); cards = store.load(con, "cards"); con.close()
        rep_, _ = grade_csv(open(a.csv, encoding="utf-8-sig").read(), sc, cards)
        if a.json or not rep_.get("holdings"):
            print(json.dumps(rep_, indent=2)); return
        im = rep_["import"]
        print(f"Collection grade {rep_['grade']} ({rep_['meaning']}), score {rep_['score']}")
        print(f"  value ${rep_['value']:,.2f} clean (${rep_['naive_value']:,.2f} at the usual market price)"
              + (f", cost ${rep_['cost']:,.2f}, gain ${rep_['gain']:,.2f}" if rep_["cost"] else ""))
        pr = rep_["parts"]
        print(f"  card quality {pr['card_quality']}   diversification {pr['diversification']}   exit liquidity {pr['exit_liquidity']}")
        print(f"  {rep_['cards']} cards, {rep_['copies']:.0f} copies, behaves like {rep_['effective_positions']} equal positions; "
              f"matched {im['rows_matched']} of {im['rows_read']} rows")
        for title, key in (("Strengths", "strengths"), ("Risks", "risks")):
            print(f"\n{title}:"); [print(f"  - {x}") for x in rep_[key]] or print("  (none)")
        print("\nBiggest drags on the grade:")
        for x in rep_["biggest_drags"]:
            print(f"  - {x['name']} ({x['grade']}, {x['weight']:.0%} of value): {x['why']}")
        print("\nTop holdings:")
        for h in rep_["holdings"][:8]:
            print(f"  {h['name']:<12} x{h['qty']:<3.0f} ${h['value']:>9,.2f}  {h['weight']:>5.1%}  grade {h['grade']}  exit ~{h['exit_days']} days")
    elif a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(a.db), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
