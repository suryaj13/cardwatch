"""Command line.

  cardquant demo                       simulate a market, run everything, print a summary
  cardquant simulate --db market.db    write a synthetic market to a database
  cardquant ingest DIR --db market.db  load real data from CSVs (see cardquant/ingest.py)
  cardquant run --db market.db         compute prices, spikes, scores and the scorecard
  cardquant serve --db market.db       start the web app and JSON API on http://127.0.0.1:8000
cardquant export-ui out --db market.db    save the web app with a frozen copy of the data (no server needed)
  cardquant portfolio my.csv --db market.db    grade a collection exported from Collectr or similar
  cardquant sentiment --db market.db --config sentiment.toml --since 2026-10-01
                                       pull chatter from every configured source and rebuild the sentiment tables
  cardquant pump --db market.db        cards whose price looks pushed, with the reasons
  cardquant positions --db market.db   cards the model would buy today, and why
  cardquant backtest --db market.db    walk-forward test: score vs outcomes, plus every simulated trade
  cardquant tune --db market.db --apply    refit score weights; keeps only changes that hold on held-back dates
  cardquant iterate --db market.db     run -> backtest -> tune -> apply -> run -> backtest, and log the change
  cardquant tcgcsv --data data/tcgcsv --db market.db    real cards, sealed product, pictures and daily prices (tcgcsv.com)
cardquant ingest-prices prices.csv --db market.db     load a plain price history (card_id,date,price,...)
  cardquant ingest-prices AllPrices.json --mtgjson --db market.db
  cardquant callouts --db market.db --min-price 20 --max-price 300 --md callouts.md
                                       scan a price band and call out fishy, speculative and thin cards
  cardquant sample-collection out.csv --db market.db   write an example collection CSV to try it with
"""
import argparse
import pandas as pd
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
    ctm = pd.to_numeric(sc["cost_to_move"], errors="coerce")
    if ctm.notna().any():
        print("\nCheapest to move (clean price $5+):")
        print(sc.assign(cost_to_move=ctm)[sc.clean_price >= 5].nsmallest(5, "cost_to_move")[cols].to_string(index=False))
    else:
        print("\nPrices only: no listings in this data, so cost to move is not available.")


def _print_backtest(res):
    print(f"Backtest: {res['rebalance_dates']} rebalance dates, {res['observations']} card-dates, "
          f"{res['first_date']} to {res['last_date']}, {res['horizon_days']}-day outcomes"
          + ("  [SIMULATED DATA]" if res.get("simulated") else "")
          + (f"  tuned weights: {', '.join(res['tuned_weights_used'])}" if res.get("tuned_weights_used") else ""))
    print("\nDoes the score rank cards? (rank correlation; t-stat; share of dates pointing the right way)")
    print(f"  {'score':<16}{'vs drawdown':>26}{'vs price swing':>26}{'vs return':>26}")
    f = lambda x: "n/a".rjust(26) if not x else f"{x['ic']:+.3f}  t={x['t_stat']}  {x['right_way']:.0%}".rjust(26)
    for sname, v in res["ic"].items():
        print(f"  {sname:<16}{f(v['fwd_drawdown'])}{f(v['fwd_swing'])}{f(v['fwd_return'])}")
    print("\nScore bands (1 = lowest scores):")
    print("  band  scores         mean return   mean drawdown   manufactured spike after")
    for b in res["bands"]:
        print(f"  {b['band']}     {b['score_range'][0]:>5.1f}-{b['score_range'][1]:<5.1f}   {b['mean_return']:>+8.1%}      {b['mean_drawdown']:>6.1%}          {b['share_manufactured']:>5.0%}")
    print("\nBy game (score vs drawdown; mean drawdown of bottom band vs top band):")
    for gk, v in res["by_game"].items():
        ic = v["ic_drawdown"]; dd = v["drawdown_bottom_vs_top"]
        print(f"  {gk:<10} IC {ic['ic'] if ic else 'n/a'}   " + (f"bottom {dd[0]:.1%} vs top {dd[1]:.1%}" if dd else ""))
    tr = res["trading"]; ru = tr["rules"]
    how = "valued at the clean price in and out" if not ru["selling_cost"] and ru["buy_at_share_of_fair_value"] == 1 else \
          f"bought at {ru['buy_at_share_of_fair_value']:.0%} of fair value, {ru['selling_cost']:.0%} given up on sale"
    print(f"\nSimulated positions ({how}; {ru['stop_loss']:.0%} stop; {ru['hold_days']}-day hold; "
          f"exit if pump score hits {ru['exit_when_pump_score_reaches']}):")
    al = tr["all"]
    if al.get("trades"):
        print(f"  {al['trades']} closed positions, {tr.get('open_positions', 0)} still open: {al['win_rate']:.0%} gained, "
              f"average {al['mean_net']:+.1%}, best {al['best']:+.0%}, worst {al['worst']:+.0%}")
    else:
        print("  no closed trades")
    bl = tr["baseline_buy_anything_that_passes_filters"]
    if bl:
        print(f"  baseline, holding any card that passes the filters: average {bl['mean_net']:+.1%} over {bl['entries']} entries")
    print("\n  setup              positions  gained   avg change     earlier / later half   verdict")
    for k, v in tr["setups"].items():
        if v.get("trades"):
            h = lambda x: "  n/a " if x is None else f"{x:+.1%}"
            print(f"  {k:<21}{v['trades']:>5}   {v['win_rate']:>4.0%}   {v['mean_net']:>+10.1%}        {h(v['earlier_half_mean_net'])} / {h(v['later_half_mean_net'])}        {v['status']}")
        else:
            print(f"  {k:<21}    0                                                       {v['status']}")


def _print_tune(rep):
    print("\nWeight tuning (learned on the first 60% of dates, judged on the held-back 40%; higher is better):")
    for g in rep["games"]:
        if "held_back_before" not in g:
            print(f"  {g['game']:<10} skipped: {g.get('reason')}"); continue
        print(f"  {g['game']:<10} held-back {g['held_back_before']:.3f} -> {g['held_back_after']:.3f}   "
              + ("ACCEPTED" if g["accepted"] else f"rejected ({g['reason']})"))
        for m in g["largest_changes"][:3] if g["accepted"] else []:
            print(f"      {m['component']:<24}{m['from']:.2f} -> {m['to']:.2f}")


def _research(a):
    """backtest, tune and iterate share one walk-forward pass."""
    from .backtest import KEEP, run_full
    from .trades import setup_status
    from .tune import tune

    def one_pass(weights):
        con = store.connect(a.db)
        t = {n: store.load(con, n) for n in ("daily", "spikes", "calendar", "sales_marked", "cards", "alerts")}
        simulated = store.has(con, "truth") and len(store.load(con, "truth")) > 0
        con.close()
        if t["daily"].empty:
            raise SystemExit("run `cardquant run` first")
        out = run_full(t["daily"], t["spikes"], t["calendar"], t["sales_marked"], t["cards"], t["alerts"],
                       a.step, a.horizon, a.min_history, a.cost, weights, buy_at=a.buy_at)
        out["summary"]["simulated"] = bool(simulated)
        return out

    def save(out):
        con = store.connect(a.db)
        p = out["panel"]
        store.save(con, "backtest_panel", p[KEEP] if len(p) else p)
        store.save(con, "trades", out["trades"])
        store.save_meta(con, "backtest", out["summary"])
        store.save_meta(con, "setup_status", setup_status(out["summary"]["trading"]))
        con.close()

    con = store.connect(a.db); weights = store.load_meta(con, "tuned_weights"); con.close()
    out = one_pass(weights)
    save(out)
    if a.cmd == "backtest":
        if a.json or "bands" not in out["summary"]:
            print(json.dumps(out["summary"], indent=2))
        else:
            _print_backtest(out["summary"])
        return
    rep, new_w = tune(out["panel"])
    if a.cmd == "tune":
        print(json.dumps(rep, indent=2)) if a.json else _print_tune(rep)
        if a.apply and new_w:
            con = store.connect(a.db); store.save_meta(con, "tuned_weights", {**(weights or {}), **new_w}); con.close()
            print(f"\nsaved tuned weights for: {', '.join(sorted(new_w))}. Run `cardquant run` to rescore with them.")
        elif new_w:
            print("\nnot saved; add --apply to keep the accepted weights")
        return
    # iterate: apply what was accepted, rescore, re-test, and log it
    before = out["summary"]
    _print_backtest(before); _print_tune(rep)
    merged = {**(weights or {}), **new_w}
    con = store.connect(a.db); store.save_meta(con, "tuned_weights", merged or None); con.close()
    run_db(a.db)                                   # rescore with tuned weights and the latest setup verdicts
    after = one_pass(merged or None)["summary"] if new_w else before
    key = lambda s: (s["ic"]["overall"]["fwd_drawdown"] or {}).get("ic")
    entry = {"data_through": before["last_date"], "accepted_for": sorted(new_w),
             "ic_drawdown_before": key(before), "ic_drawdown_after": key(after),
             "games": [{k: g.get(k) for k in ("game", "held_back_before", "held_back_after", "accepted", "reason")} for g in rep["games"]],
             "setups": {k: v["status"] for k, v in before["trading"]["setups"].items()}}
    con = store.connect(a.db)
    log = store.load_meta(con, "tuning_log", [])
    store.save_meta(con, "tuning_log", log + [entry]); con.close()
    print(f"\nIteration {len(log) + 1} logged. Score vs drawdown: {entry['ic_drawdown_before']} -> {entry['ic_drawdown_after']} "
          f"(more negative is better). Tuned: {', '.join(sorted(new_w)) or 'nothing accepted'}.")
    print("The held-back dates are now used up for these weights. Run `cardquant iterate` again when new data arrives.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cardquant", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "simulate"):
        p = sub.add_parser(name)
        p.add_argument("--db", default="market.db"); p.add_argument("--cards", type=int, default=200)
        p.add_argument("--days", type=int, default=150); p.add_argument("--seed", type=int, default=7)
        p.add_argument("--games", default="one_piece,magic,pokemon,sports")
        p.add_argument("--price-only", action="store_true", help="a market with prices only, shaped like the real TCGplayer data")
    p = sub.add_parser("ingest"); p.add_argument("dir"); p.add_argument("--db", default="market.db")
    p = sub.add_parser("run"); p.add_argument("--db", default="market.db"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("serve"); p.add_argument("--db", default="market.db")
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    for name in ("backtest", "tune", "iterate"):
        p = sub.add_parser(name); p.add_argument("--db", default="market.db"); p.add_argument("--step", type=int, default=7)
        p.add_argument("--horizon", type=int, default=30)
        p.add_argument("--cost", type=float, default=0.0, help="share given up on each sale; 0 values cards as assets at the clean price")
        p.add_argument("--buy-at", type=float, default=1.0, help="share of fair value you pay, e.g. 0.8 for a dealer-style buy")
        p.add_argument("--min-history", type=int, default=45); p.add_argument("--json", action="store_true")
        if name == "tune":
            p.add_argument("--apply", action="store_true", help="save accepted weights so the next run uses them")
    p = sub.add_parser("sentiment"); p.add_argument("--db", default="market.db"); p.add_argument("--config", required=True)
    p.add_argument("--since", required=True); p.add_argument("--scorer", default="lexicon", choices=["lexicon", "transformer"])
    p = sub.add_parser("creators", help="how the assets each followed YouTube channel named did afterwards"); p.add_argument("--db", default="market.db")
    p = sub.add_parser("pump"); p.add_argument("--db", default="market.db"); p.add_argument("--min", type=float, default=35); p.add_argument("--top", type=int, default=20)
    p = sub.add_parser("positions"); p.add_argument("--db", default="market.db")
    p = sub.add_parser("ingest-prices"); p.add_argument("file"); p.add_argument("--db", default="market.db"); p.add_argument("--mtgjson", action="store_true")
    p = sub.add_parser("callouts"); p.add_argument("--db", default="market.db")
    p.add_argument("--min-price", type=float); p.add_argument("--max-price", type=float)
    p.add_argument("--game", default="", help="one_piece, magic, pokemon or sports; default all, each in its own price band")
    p.add_argument("--top", type=int, default=15); p.add_argument("--md"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("portfolio"); p.add_argument("csv"); p.add_argument("--db", default="market.db"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("export-ui"); p.add_argument("out"); p.add_argument("--db", default="market.db")
    p = sub.add_parser("tcgcsv", help="real cards, sealed product, pictures and daily prices from tcgcsv.com")
    p.add_argument("--data", default="data/tcgcsv", help="folder that keeps the catalog and price history between runs")
    p.add_argument("--db", default="market.db"); p.add_argument("--games", default="magic,pokemon,one_piece")
    p.add_argument("--top", type=int, default=1000, help="singles to follow per game, most valuable first")
    p.add_argument("--sealed-top", type=int, help="sealed products to follow per game (default: top / 4)")
    p.add_argument("--min-price", type=float, default=5.0); p.add_argument("--days", type=int, default=120)
    p.add_argument("--no-backfill", action="store_true", help="skip the one-time download of past days")
    p.add_argument("--max-groups", type=int, help="only the first N sets per game, for a quick trial")
    p = sub.add_parser("sample-collection"); p.add_argument("out"); p.add_argument("--db", default="market.db")
    p.add_argument("--cards", type=int, default=25); p.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    if a.cmd in ("demo", "simulate"):
        if a.price_only:
            from .ingest import from_price_history
            from .simulate import simulate_price_only
            hist, truth = simulate_price_only(a.cards, min(a.days, 120), a.seed)
            _write(a.db, from_price_history(hist))
            con = store.connect(a.db)
            store.save_meta(con, "data_source", {"name": "built-in simulator, prices only", "url": "https://github.com/suryaj13/cardquant",
                                                 "updated": "made up", "simulated": True})
            con.close()
        else:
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
    elif a.cmd in ("backtest", "tune", "iterate"):
        _research(a)
    elif a.cmd == "sentiment":
        import tomllib
        import pandas as pd
        from .sentiment import aggregate, collect, make_scorer
        with open(a.config, "rb") as f:
            cfg = tomllib.load(f)
        con = store.connect(a.db); cards = store.load(con, "cards")
        linked, interest, report = collect(cfg, cards, a.since, make_scorer(a.scorer))
        old = store.load(con, "posts") if store.has(con, "posts") else linked.iloc[:0]
        gone = {k for r in report for k in r.get("retired", [])}           # channels that are no longer followed: forget their posts
        if gone and len(old):
            print(f"  dropped {int((old['source'].eq('youtube') & old['author'].isin(gone)).sum())} stored links from {len(gone)} channel(s) no longer followed")
            old = old[~(old["source"].eq("youtube") & old["author"].isin(gone))]
        posts = pd.concat([old, linked], ignore_index=True).drop_duplicates(["source", "post_id", "card_id"], keep="last")
        store.save(con, "posts", posts)
        sent, per = aggregate(posts)
        store.save(con, "sentiment", sent); store.save(con, "sentiment_sources", per)
        if len(interest):
            keep = store.load(con, "search_interest") if store.has(con, "search_interest") else interest.iloc[:0]
            store.save(con, "search_interest", pd.concat([keep, interest]).drop_duplicates(["card_id", "date"], keep="last"))
        followed = [d for r in report for d in r.get("details", [])]
        if followed:                                 # who was followed, for the creator track record
            store.save_meta(con, "youtube_channels", followed)
        con.close()
        for d in followed:
            print(f"  channel  {d['name']:<28} " + (f"not refreshed today ({d['stale']}), earlier videos kept ({d['title']})" if d.get("stale") else
                                                     f"{d['videos']} videos, {d['transcripts']} transcripts read ({d['title']})" if d["ok"] else f"SKIPPED: {d['error']}"))
        for r in report:
            if r.get("failed"):
                print(f"  {r['source']:<8} {len(r['failed'])} searches failed and were skipped: {'; '.join(r['failed'][:3])}")
        for r in report:
            extra = f", {r['linked_to_cards']} mention a card we track" if "linked_to_cards" in r else ""
            print(f"  {r['source']:<8} " + (f"ok: {r['rows']} {r['kind']}{extra}" if r["ok"] else f"SKIPPED: {r['error']}"))
        print(f"{len(linked)} new post-card links; {len(posts)} stored; sentiment covers {sent.card_id.nunique()} cards. "
              "Run `cardquant run` to rescore.")
    elif a.cmd == "creators":
        from .creators import report
        con = store.connect(a.db)
        chans = store.load_meta(con, "youtube_channels")
        if not chans or not store.has(con, "posts"):
            raise SystemExit("no channels followed yet: add [youtube] channels to the sentiment config, then `cardquant sentiment`")
        r = report(store.load(con, "posts"), store.load(con, "daily"), store.load(con, "cards"), chans,
                   store.load(con, "scores") if store.has(con, "scores") else None, store.load(con, "signals") if store.has(con, "signals") else None)
        con.close()
        pc = lambda v: "   –  " if v is None else f"{v:+6.1%}"
        print(f"{r['followed']} channels, {r['calls']} calls, {r['price_days']} days of prices. Excess = return minus the same game's average asset; beat = did better than its middle asset.")
        print(f"{'channel':<30}{'named':>6}  " + "  ".join(f"{h:>3}d: calls  beat    mean" for h in r["horizons"]))
        for row in r["channels"] + [r["overall"]]:
            cells = []
            for h in r["horizons"]:
                s = row["horizons"][str(h)]
                cells.append(f"      {s['calls']:>5} {'  – ' if s['beat_market'] is None else format(s['beat_market'], '4.0%')}  {pc(s['mean_excess'])}")
            print(f"{row['channel'][:29]:<30}{row['assets_named']:>6}  " + "  ".join(cells))
            v = row["horizons"][str(r["horizons"][1])]["verdict"]
            print(f"{'':<30}        30 days: {v}" + ("; early rise is given back by 60 days" if row.get("gives_back") else ""))
        for x in r["not_found"]:
            print(f"  not followed: {x['name']} ({x['error']})")
        print(f"\nNamed for the first time in the last {r['fresh_days']} days:")
        for f in r["fresh"][:20]:
            print(f"  {f['first_named']}  {f['name'][:44]:<44} {', '.join(f['channels'])[:40]:<40} since {pc(f['change_since_named'])}  {'; '.join(f['notes'])}")
    elif a.cmd == "pump":
        con = store.connect(a.db)
        df = store.query(con, "SELECT g.*, c.name, c.game, s.clean_price, s.grade FROM signals g JOIN cards c USING (card_id) "
                              "JOIN scores s USING (card_id) WHERE g.pump_score >= ? ORDER BY g.pump_score DESC LIMIT ?", (a.min, a.top))
        con.close()
        print(f"{len(df)} cards with a pump score of {a.min:.0f} or more (60+ pumped, 35-59 frothy):")
        for r in df.itertuples():
            print(f"\n  {r.name} ({r.game}) ${r.clean_price:,.2f}  pump {r.pump_score:.0f} [{r.pump_label}]  grade {r.grade}")
            for w in json.loads(r.pump_reasons):
                print(f"    - {w}")
    elif a.cmd == "positions":
        con = store.connect(a.db)
        df = store.query(con, "SELECT g.*, c.name, c.game, s.grade, s.verdict FROM signals g JOIN cards c USING (card_id) "
                              "JOIN scores s USING (card_id) WHERE g.would_buy = 1 ORDER BY g.n_setups DESC, g.quality DESC")
        status = store.load_meta(con, "setup_status", {})
        open_ = store.load(con, "trades", "WHERE status='open' ORDER BY entry_date") if store.has(con, "trades") else None
        con.close()
        print(f"Would buy today: {len(df)} card(s)" + ("" if status else "   (setups are untested until you run `cardquant backtest`)"))
        for r in df.itertuples():
            print(f"\n  {r.name} ({r.game}) fair value ${r.fair_price:,.2f}  quality {r.quality:.0f} grade {r.grade}  pump {r.pump_score:.0f}")
            for k, why in json.loads(r.setups).items():
                st = status.get(k, {}).get("status", "untested")
                print(f"    - {k} [{st}]: {why}")
        if open_ is not None and len(open_):
            print(f"\nStill open from the backtest ({len(open_)}):")
            for r in open_.itertuples():
                print(f"  {r.card_id}  entered {r.entry_date} at ${r.entry_price:,.2f}, now worth ${r.exit_price:,.2f} ({r.net_return:+.0%})  {r.why}")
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
    elif a.cmd == "tcgcsv":
        from .tcgcsv import sync
        tables, source = sync(a.data, tuple(a.games.split(",")), a.top, a.sealed_top, a.min_price, a.days,
                              not a.no_backfill, a.max_groups)
        _write(a.db, tables)
        con = store.connect(a.db); store.save_meta(con, "data_source", source); con.close()
        print(f"loaded {len(tables['cards'])} real assets into {a.db}. Next: cardquant run --db {a.db}")
    elif a.cmd == "export-ui":
        from .export import export_snapshot
        r = export_snapshot(a.db, a.out)
        print(f"wrote {r['dir']}/index.html and snapshot.json ({r['assets']} assets, {r['bytes'] / 1e6:.1f} MB)")
    elif a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(a.db), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
