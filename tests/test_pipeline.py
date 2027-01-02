import json
import re
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from cardwatch import store
from cardwatch.api import create_app
from cardwatch.ingest import load_dir
from cardwatch.pipeline import run, run_db
from cardwatch.simulate import simulate


@pytest.fixture(scope="module")
def market():
    return simulate(n_cards=60, days=130, seed=3, games=("one_piece",), sealed=0)


@pytest.fixture(scope="module")
def result(market):
    return run(market)


@pytest.fixture(scope="module")
def db(tmp_path_factory, market):
    path = str(tmp_path_factory.mktemp("db") / "m.db")
    con = store.connect(path)
    for name, df in market.items():
        store.save(con, name, df)
    con.close()
    run_db(path)
    return path


def test_every_card_scored_in_range(market, result):
    sc = result["scores"]
    assert len(sc) == len(market["cards"])
    for col in ["overall", "hard_to_move", "demand_is_real", "easy_to_sell", "price_is_steady"]:
        assert sc[col].between(0, 100).all()
    assert sc["score_confidence"].between(0, 1).all()


def test_cancelled_sales_never_count(result):
    m = result["sales_marked"]
    assert (m.loc[m.status == "cancelled", "held_reason"] == "cancelled or unpaid").all()


def test_fake_comps_do_not_move_clean_price(market, result):
    truth, daily = market["truth"], result["daily"]
    for r in truth[truth.kind == "fakecomp"].itertuples():
        g = daily[daily.card_id == r.card_id].reset_index(drop=True)
        before = g.clean_price[r.day_index - 1]
        after = g.clean_price[r.day_index:r.day_index + 5].max()
        assert after <= before * 1.4, r.card_id


def test_detector_beats_chance_and_spares_real_demand(result):
    g = result["scorecard"]["vs_ground_truth"]
    assert g["precision"] >= 0.8
    assert g["recall"] >= 0.55
    assert g["by_kind"]["buyout"]["flagged_manufactured"] >= 0.8 * g["by_kind"]["buyout"]["events"]
    assert g["real_demand_wrongly_flagged"] <= 0.1 * g["by_kind"]["organic"]["events"] + 1


def test_manufactured_spikes_give_back_more(result):
    by = result["scorecard"]["by_label"]
    assert by["manufactured"]["median_giveback"] > by["organic"]["median_giveback"] + 0.5


def test_thin_cards_are_cheaper_to_move(result):
    last = result["daily"].groupby("card_id").tail(1)
    thin, deep = last[last.n_listings <= 8], last[last.n_listings >= 60]
    if len(thin) and len(deep):
        assert (thin.cost_to_move / thin.low_ask).median() < (deep.cost_to_move / deep.low_ask).median()


def test_spikes_carry_evidence(result):
    sp = result["spikes"]
    assert set(sp.label) <= {"manufactured", "organic", "unclear"}
    assert (sp.loc[sp.label != "unclear", "evidence"].str.len() > 0).all()


def test_api(db):
    c = TestClient(create_app(db))
    assert c.get("/health").json()["ok"]
    cards = c.get("/cards?limit=5&sort=cost_to_move&order=asc").json()
    assert len(cards) == 5 and cards[0]["cost_to_move"] <= cards[-1]["cost_to_move"]
    cid = cards[0]["card_id"]
    one = c.get(f"/cards/{cid}").json()
    assert set(one["score"]["components"]) == {"hard_to_move", "demand_is_real", "easy_to_sell", "price_is_steady"}
    assert one["score"]["grade"] in "ABCDF" and one["score"]["verdict"]
    assert "daily_volatility" in one["score"]["metrics"]
    hist = c.get(f"/cards/{cid}/score-history").json()
    assert len(hist) >= 2 and hist[-1]["asof"] == one["score"]["asof"]
    assert c.get("/alerts?limit=5").status_code == 200
    m = c.get("/methodology").json()
    assert sum(len(v) for v in m["components"].values()) == 33
    assert {g["key"] for g in m["games"]} == {"one_piece", "magic", "pokemon", "sports"}
    assert "score_validation" in c.get("/scorecard").json()
    assert set(one["score"]["case"]) == {"for", "against"}
    picks = c.get("/screen?min_overall=60&max_event_risk=0.1&no_manufactured_spikes=true&limit=10").json()
    assert all(p["overall"] >= 60 and p["event_risk"] <= 0.1 and not p["metrics"]["manufactured_spikes"] for p in picks)
    assert c.get("/screen?min_deck_share=0.05").json() == [p for p in c.get("/screen?min_deck_share=0.05").json() if p["metrics"]["deck_share"] >= 0.05]
    assert isinstance(one["score"]["flags"], list)
    assert len(c.get(f"/cards/{cid}/history?days=30").json()) == 30
    assert c.get(f"/cards/{cid}/holdouts").status_code == 200
    assert c.get("/spikes?label=manufactured").status_code == 200
    assert c.get("/rankings/easiest-to-move?limit=3").status_code == 200
    assert "by_label" in c.get("/scorecard").json()
    assert c.get("/cards/NOPE").status_code == 404
    assert c.get("/cards?sort=drop_table").status_code == 400


def test_csv_ingest_with_only_required_files(tmp_path, market):
    market["cards"][["card_id", "name"]].to_csv(tmp_path / "cards.csv", index=False)
    keep = market["cards"].card_id[:8]
    l = market["listings"]; s = market["sales"]
    l[l.card_id.isin(keep)][["card_id", "date", "seller_id", "price"]].to_csv(tmp_path / "listings.csv", index=False)
    s[s.card_id.isin(keep)][["card_id", "date", "price"]].to_csv(tmp_path / "sales.csv", index=False)
    tables = load_dir(str(tmp_path))
    tables["cards"] = tables["cards"][tables["cards"].card_id.isin(keep)]
    res = run(tables)
    assert len(res["scores"]) == 8
    comps = json.loads(res["scores"].components.iloc[0])
    assert comps["demand_is_real"]["play_demand"] is None      # absent data is skipped, not zero
    assert res["scores"].overall.between(0, 100).all()


def test_component_weights_and_descriptions_line_up():
    from cardwatch.score import COMPONENT_W, DESCRIPTIONS, WEIGHTS
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-9
    for sub, comp in COMPONENT_W.items():
        assert abs(sum(comp.values()) - 1) < 1e-9, sub
        assert set(comp) <= set(DESCRIPTIONS)


def test_every_component_is_computed_on_full_data(result):
    from cardwatch.score import COMPONENT_W
    comps = [json.loads(c) for c in result["scores"].components]
    for sub, comp in COMPONENT_W.items():
        for key in comp:
            vals = [c[sub][key] for c in comps if c[sub][key] is not None]
            assert vals, f"{sub}.{key} never computed"
            assert all(0 <= v <= 1 for v in vals), f"{sub}.{key} out of range"


def test_past_scores_ignore_the_future(market, result):
    """Scoring as of day 80 must give the same answer whether or not later days exist."""
    import numpy as np
    from cardwatch.pipeline import run as run_all
    cut = sorted(market["listings"].date.unique())[80]
    early = {k: (v[v.date <= cut] if "date" in v.columns and k not in ("calendar", "truth") else v) for k, v in market.items()}
    a = run_all(early)["scores"].set_index("card_id")
    hist = result["score_history"]
    # the full run's history may not contain day 80 exactly, so recompute directly
    from cardwatch.score import score_cards
    daily_by = {cid: g.reset_index(drop=True) for cid, g in result["daily"].groupby("card_id", sort=False)}
    dates = np.array(sorted(result["daily"].date.unique()), dtype=object)
    b = score_cards(daily_by, result["spikes"], market["calendar"], dates, result["sales_marked"], market["cards"], asof_i=80).set_index("card_id")
    assert (a["cost_to_move"] - b["cost_to_move"]).abs().max() < 1e-6
    assert (a["clean_price"] - b["clean_price"]).abs().max() < 1e-6
    assert (a["hard_to_move"] - b["hard_to_move"]).abs().max() < 0.5


def test_fake_sales_raise_alerts(market, result):
    truth, alerts = market["truth"], result["alerts"]
    fake = set(truth[truth.kind == "fakecomp"].card_id)
    assert len(fake & set(alerts.card_id)) >= 0.8 * len(fake)


def test_cases_give_reasons_on_both_sides(result):
    cases = [json.loads(c) for c in result["scores"].case]
    assert sum(bool(c["for"]) for c in cases) >= 0.9 * len(cases)
    assert any(c["against"] for c in cases)
    text = " ".join(" ".join(c["for"] + c["against"]) for c in cases)
    for word in ["tournament", "chatter", "reprint", "stores pay", "graded"]:
        assert word in text, word


COLLECTION = """Product Name,Set,Quantity,Average Cost Paid,Grade
Card 0001,OP01,3,$12.50,Near Mint
Card 0002,,1,,
card 0003,x,2,4.00,PSA 10
Not A Real Card,OP99,1,1.00,
"""


def test_portfolio_grade(result, market):
    from cardwatch.portfolio import grade_csv
    rep, matched = grade_csv(COLLECTION, result["scores"], market["cards"])
    assert rep["import"] == {"rows_read": 4, "rows_matched": 3, "rows_unmatched": 1,
                             "columns_used": {"name": "Product Name", "set": "Set", "qty": "Quantity",
                                              "cost": "Average Cost Paid", "condition": "Grade"}}
    assert rep["unmatched"][0]["reason"] == "card not in our catalogue"
    assert rep["grade"] in "ABCDF" and 0 <= rep["score"] <= 100
    assert abs(sum(h["weight"] for h in rep["holdings"]) - 1) < 1e-3
    assert abs(sum(h["value"] for h in rep["holdings"]) - rep["value"]) < 0.05
    one = next(h for h in rep["holdings"] if h["card_id"] == "OP-0001")
    assert one["qty"] == 3 and one["cost"] == 37.5 and one["condition_note"] == "Near Mint"
    assert rep["cost"] == 45.5           # 3 x 12.50 + 2 x 4.00; the holding with no cost is left out
    assert set(rep["exposure"]) == {"event_risk", "fragile_or_manipulated", "slow_to_sell", "largest_card", "largest_set"}


def test_concentrated_collection_scores_lower_on_diversification(result, market):
    from cardwatch.portfolio import grade_csv
    ids = list(market["cards"].card_id[:20])
    spread = "card_id,qty\n" + "\n".join(f"{i},1" for i in ids)
    lumpy = "card_id,qty\n" + f"{ids[0]},500\n" + "\n".join(f"{i},1" for i in ids[1:])
    a, _ = grade_csv(spread, result["scores"], market["cards"])
    b, _ = grade_csv(lumpy, result["scores"], market["cards"])
    assert a["parts"]["diversification"] > b["parts"]["diversification"]
    assert b["exposure"]["largest_card"] > 0.5 and any("one card" in r for r in b["risks"])


def test_portfolio_api_round_trip(db):
    c = TestClient(create_app(db))
    made = c.post("/portfolios?name=Mine", content=COLLECTION).json()
    pid = made["portfolio_id"]
    assert len(pid) == 32 and made["import"]["rows_matched"] == 3
    got = c.get(f"/portfolios/{pid}").json()
    assert got["name"] == "Mine" and got["value"] == made["value"] and len(got["unmatched"]) == 1
    again = c.put(f"/portfolios/{pid}", content="card_id,qty\nOP-0005,2\n").json()
    assert again["cards"] == 1 and c.get(f"/portfolios/{pid}").json()["cards"] == 1
    assert c.post("/portfolios", content="foo,bar\n1,2\n").status_code == 400
    assert c.post("/portfolios", content="").status_code == 400
    assert c.get("/portfolios/" + "0" * 32).status_code == 404
    assert c.put("/portfolios/" + "0" * 32, content=COLLECTION).status_code == 404
    c.delete(f"/portfolios/{pid}")
    assert c.get(f"/portfolios/{pid}").status_code == 404


def test_callouts(result, market):
    from cardwatch.callouts import build_callouts, render_markdown
    res = build_callouts(result["scores"], result["spikes"], result["alerts"], market["cards"], min_price=5, max_price=500)
    assert res and all(5 <= c["displayed_price"] <= 500 for c in res)
    assert [c["severity"] for c in res] == sorted((c["severity"] for c in res), reverse=True)
    assert {c["kind"] for c in res} <= {"fishy", "speculative", "thin"} and all(c["evidence"] for c in res)
    narrow = build_callouts(result["scores"], result["spikes"], result["alerts"], market["cards"], min_price=50, max_price=60)
    assert len(narrow) <= len(res)
    md = render_markdown(res, result["scorecard"], simulated=True)
    assert "SAMPLE OUTPUT FROM SIMULATED DATA" in md and "no seller or buyer is named" in md
    blob = json.dumps(res) + md
    assert "s_new_" not in blob and "b_manip" not in blob and "b_new_" not in blob     # never leak account ids


def test_callouts_api(db):
    c = TestClient(create_app(db))
    all_ = c.get("/callouts?min_price=1&max_price=10000&limit=500").json()
    thin = c.get("/callouts?min_price=1&max_price=10000&kind=thin&limit=500").json()
    assert all_ and all(x["kind"] == "thin" for x in thin) and len(thin) <= len(all_)


# ---------------- multi-game ----------------
@pytest.fixture(scope="module")
def multi():
    return simulate(n_cards=80, days=130, seed=5)


@pytest.fixture(scope="module")
def multi_result(multi):
    return run(multi)


@pytest.fixture(scope="module")
def multi_db(tmp_path_factory, multi):
    path = str(tmp_path_factory.mktemp("mdb") / "m.db")
    con = store.connect(path)
    for name, df in multi.items():
        store.save(con, name, df)
    con.close()
    run_db(path)
    return path


def test_game_names_map_to_profiles():
    from cardwatch.games import game_key
    assert game_key("Pokémon") == game_key("pokemon") == game_key("Pokemon TCG") == "pokemon"
    assert game_key("Magic: The Gathering") == game_key("MTG") == "magic"
    assert game_key("One Piece") == game_key("one_piece") == "one_piece"
    assert game_key("Basketball") == game_key("Sports cards") == "sports"
    assert game_key("Yu-Gi-Oh") == game_key("") == game_key(None) == "default"


def test_profiles_reweight_but_stay_normalised():
    from cardwatch.games import PROFILES, component_weights
    from cardwatch.score import COMPONENT_W
    for key in PROFILES:
        for sub, comp in component_weights(COMPONENT_W, key).items():
            assert abs(sum(comp.values()) - 1) < 1e-9, (key, sub)
    w = {k: component_weights(COMPONENT_W, k) for k in PROFILES}
    assert w["magic"]["demand_is_real"]["play_demand"] > w["one_piece"]["demand_is_real"]["play_demand"] > w["pokemon"]["demand_is_real"]["play_demand"]
    assert w["sports"]["price_is_steady"]["graded_supply_steady"] > w["magic"]["price_is_steady"]["graded_supply_steady"]


def test_all_four_games_are_scored(multi_result):
    cards, sc = multi_result["cards"], multi_result["scores"]
    assert set(cards.game_key) == {"one_piece", "magic", "pokemon", "sports"}
    assert len(sc) == len(cards) and sc.overall.between(0, 100).all()
    by_game = sc.merge(cards[["card_id", "game_key"]])
    assert (by_game.groupby("game_key").percentile.max() >= 95).all()       # percentile is ranked within each game


def test_game_rules_change_the_case(multi, multi_result):
    cards = multi_result["cards"].set_index("card_id")
    text = {r.card_id: " ".join(json.loads(r.case)["for"] + json.loads(r.case)["against"]) for r in multi_result["scores"].itertuples()}
    sports = [t for cid, t in text.items() if cards.at[cid, "game_key"] == "sports"]
    assert not any("tournament" in t or "reprint" in t for t in sports)
    assert any("player performance" in t for t in sports)
    assert any("serial numbered" in t for t in sports)
    reserved = [cid for cid in cards.index if cards.at[cid, "rarity"] == "Reserved"]
    assert reserved and all("can never be reprinted" in text[c] and "reprint risk" not in text[c] for c in reserved)
    sp_events = multi["calendar"][multi["calendar"].kind == "new_release"].card_id
    assert any("new release risk" in text[c] for c in sp_events)


def test_filters_and_game_endpoints(multi_db):
    c = TestClient(create_app(multi_db))
    games = {g["key"]: g for g in c.get("/games").json()}
    assert set(games) == {"one_piece", "magic", "pokemon", "sports"} and all(g["cards"] >= 20 for g in games.values())
    pk = c.get("/cards?game=Pokémon&product_type=single&limit=500").json()
    assert len(pk) == 20 and all(x["game_key"] == "pokemon" and x["product_type"] == "single" for x in pk)
    f = c.get("/filters?game=sports").json()
    assert f["variant"] and all(v in ("Raw", "PSA 9", "PSA 10", "BGS 9.5", "Sealed") for v in f["variant"])
    v = f["variant"][0]
    got = c.get(f"/cards?game=sports&variant={v}&limit=500").json()
    assert got and all(x["variant"] == v and x["game_key"] == "sports" for x in got)
    serial = c.get("/screen?game=sports&serial=true&limit=500").json()
    assert all(x["print_run"] is not None for x in serial)
    rook = c.get("/cards?rookie=true&limit=500").json()
    assert rook and all(x["rookie"] == 1 and x["game_key"] == "sports" for x in rook)
    assert all(x["game_key"] == "magic" for x in c.get("/rankings/easiest-to-move?game=mtg").json())
    assert all(x["game"] == "Magic: The Gathering" for x in c.get("/spikes?game=magic").json())
    assert all(x["game_key"] == "sports" for x in c.get("/callouts?game=sports").json())
    assert c.get("/cards?game=nonsense").json() == []


def test_callouts_use_each_games_price_band(multi_result, multi):
    from cardwatch.callouts import build_callouts
    from cardwatch.games import PROFILES
    res = build_callouts(multi_result["scores"], multi_result["spikes"], multi_result["alerts"], multi["cards"], min_severity=0)
    assert res
    for x in res:
        lo, hi = PROFILES[x["game_key"]]["price_band"]
        assert lo <= x["displayed_price"] <= hi
    only = build_callouts(multi_result["scores"], multi_result["spikes"], multi_result["alerts"], multi["cards"], game="pokemon", min_severity=0)
    assert only and {x["game_key"] for x in only} == {"pokemon"}
    assert not any("tournament" in " ".join(x["evidence"]) for x in res if x["game_key"] == "sports")


def test_portfolio_across_games(multi_result, multi):
    from cardwatch.portfolio import grade_csv
    cards = multi_result["cards"]
    rows = ["card_id,qty"] + [f"{cid},1" for g in ("one_piece", "magic", "pokemon", "sports") for cid in cards[cards.game_key == g].card_id[:4]]
    rep, _ = grade_csv("\n".join(rows), multi_result["scores"], multi["cards"])
    assert len(rep["by_game"]) == 4 and abs(sum(rep["by_game"].values()) - 1) < 0.01
    assert {h["game"] for h in rep["holdings"]} == {"One Piece", "Magic: The Gathering", "Pokémon", "Sports cards"}
    who = cards[(cards.game_key == "sports") & (cards.subject != "")].iloc[0]
    same = cards[(cards.game_key == "sports") & (cards.subject == who.subject)].card_id
    lumpy = "card_id,qty\n" + "\n".join(f"{cid},50" for cid in same) + "\n" + "\n".join(f"{cid},1" for cid in cards[cards.game_key == "magic"].card_id[:3])
    rep2, _ = grade_csv(lumpy, multi_result["scores"], multi["cards"])
    assert who.subject in rep2["by_subject"]


# ---------------- backtest ----------------
@pytest.fixture(scope="module")
def bt(multi_result, multi):
    from cardwatch.backtest import run_backtest
    return run_backtest(multi_result["daily"], multi_result["spikes"], multi["calendar"], multi_result["sales_marked"],
                        multi_result["cards"], step=14, horizon=30)


def test_backtest_shape(bt):
    from cardwatch.score import COMPONENT_W
    res, panel = bt
    assert res["rebalance_dates"] >= 3 and res["observations"] == len(panel)
    assert [b["band"] for b in res["bands"]] == [1, 2, 3, 4, 5]
    assert res["bands"][0]["score_range"][1] <= res["bands"][-1]["score_range"][0] + 15
    assert set(res["ic"]) == {"overall", "hard_to_move", "demand_is_real", "easy_to_sell", "price_is_steady"}
    assert len(res["components"]) == sum(len(c) for c in COMPONENT_W.values())
    assert set(res["by_game"]) == {"one_piece", "magic", "pokemon", "sports"}
    assert abs(res["basket"]["top_band_net_of_costs"] - res["basket"]["top_band_gross"]) < 1e-9      # no cost by default
    assert (panel.fwd_drawdown >= 0).all() and panel.fwd_return.gt(-1).all()


def test_backtest_never_looks_ahead(multi, multi_result):
    """Outcomes for a date must equal what you get from the raw clean prices after that date."""
    from cardwatch.backtest import run_backtest
    _, panel = run_backtest(multi_result["daily"], multi_result["spikes"], multi["calendar"], multi_result["sales_marked"],
                            multi_result["cards"], step=30, horizon=30)
    r = panel.dropna(subset=["fwd_return"]).iloc[0]
    g = multi_result["daily"][multi_result["daily"].card_id == r.card_id].reset_index(drop=True)
    i = g.index[g.date == r['asof']][0]
    assert abs(g.clean_price[i] - r.clean_price) < 1e-9
    assert abs(g.clean_price[i + 30] / g.clean_price[i] - 1 - r.fwd_return) < 1e-9
    # and the score on that date matches a run that never saw the later data
    early = {k: (v[v.date <= r['asof']] if "date" in v.columns and k not in ("calendar", "truth") else v) for k, v in multi.items()}
    then = run(early)["scores"].set_index("card_id")
    assert abs(then.at[r.card_id, "price_is_steady"] - r.price_is_steady) < 0.5


def test_price_history_only_mode(multi):
    """A plain price table (no listings, no buyers) still scores and backtests; supply parts are skipped."""
    from cardwatch.backtest import run_backtest
    from cardwatch.ingest import from_price_history
    s = multi["sales"]; s = s[s.status == "settled"]
    prices = s.groupby(["card_id", "date"]).price.median().reset_index().merge(multi["cards"][["card_id", "name", "game", "set_code"]])
    tables = from_price_history(prices)
    res = run(tables)
    sc = res["scores"]
    assert len(sc) == prices.card_id.nunique() and sc.overall.between(0, 100).all()
    comps = json.loads(sc.components.iloc[0])
    assert comps["hard_to_move"]["cost_to_move"] is None and comps["price_is_steady"]["low_volatility"] is not None
    # nothing that needs buyers, sellers or order counts is given a value, and the card says so
    assert all(v is None for v in comps["hard_to_move"].values())
    assert all(comps["demand_is_real"][k] is None for k in ("buyer_spread", "independent_buyers", "no_wash_pairs", "sales_complete"))
    assert comps["easy_to_sell"]["sale_cadence"] is not None and comps["easy_to_sell"]["sales_depth"] is None
    assert sc.hard_to_move.isna().all() and res["scorecard"]["price_only"] and len(res["alerts"]) == 0
    assert any("prices only" in x for x in json.loads(sc["case"].iloc[0])["against"])
    m = json.loads(sc.metrics.iloc[0])
    assert m["price_only"] is True and 0 <= m["price_moved_days_30d"] <= 30
    if len(res["spikes"]):
        assert not res["spikes"].evidence.str.contains("buyers paid").any()
    out, panel = run_backtest(res["daily"], res["spikes"], tables["calendar"], res["sales_marked"], res["cards"], step=30)
    assert out["observations"] > 0 and out["bands"]


def test_backtest_api(multi_db):
    from cardwatch.cli import main
    c = TestClient(create_app(multi_db))
    assert c.get("/backtest").status_code == 503
    main(["backtest", "--db", multi_db, "--step", "30", "--json"])
    res = c.get("/backtest").json()
    assert res["simulated"] is True and res["bands"]
    cid = c.get("/cards?limit=1").json()[0]["card_id"]
    rows = c.get(f"/cards/{cid}/backtest").json()
    assert rows and {"asof", "overall", "fwd_return", "fwd_drawdown"} <= set(rows[0])


# ---------------- pump score, setups, trades, tuning ----------------
@pytest.fixture(scope="module")
def full(multi_result, multi):
    from cardwatch.backtest import run_full
    return run_full(multi_result["daily"], multi_result["spikes"], multi["calendar"], multi_result["sales_marked"],
                    multi_result["cards"], multi_result["alerts"], step=7)


def test_pump_score_separates_pushed_prices_from_real_demand(full, multi):
    """Just after an injected buyout or ghost-listing event the pump score should be high; after real demand, low."""
    pushed, real = [], []
    for ev in multi["truth"].itertuples():
        hit = [sig for i, sig in full["signals"] if ev.day_index + 1 <= i <= ev.day_index + 8]
        if not hit:
            continue
        score = float(hit[0].set_index("card_id").at[ev.card_id, "pump_score"])
        (pushed if ev.kind in ("buyout", "ghost") else real if ev.kind == "organic" else []).append(score)
    assert len(pushed) >= 5 and len(real) >= 5
    assert sum(s >= 35 for s in pushed) >= 0.7 * len(pushed)
    assert sum(s >= 35 for s in real) <= 0.2 * len(real)
    quiet = full["signals"][0][1]
    assert (quiet.pump_score < 35).mean() > 0.8                      # most cards, most of the time, are clean


def test_signals_never_buy_a_blocked_card(multi_result):
    sig = multi_result["signals"]
    assert len(sig) == len(multi_result["scores"]) and sig.pump_score.between(0, 100).all()
    assert set(sig.pump_label) <= {"clean", "frothy", "pumped"}
    buy = sig[sig.would_buy]
    assert all(json.loads(b) == [] for b in buy.blockers) and (buy.n_setups > 0).all() and (buy.pump_score < 35).all()
    blocked = sig[~sig.passes_filters]
    assert not blocked.would_buy.any()


def test_trades_follow_the_rules(full, multi_result):
    from cardwatch.trades import COST, HOLD_DAYS, STOP
    t = full["trades"]
    assert len(t) > 0
    closed = t[t.status == "closed"]
    assert set(closed.exit_reason) <= {"stop", "pump flagged", "time"} and (closed.days_held > 0).all()
    assert COST == 0 and (closed.net_return == closed.gross_return).all()           # assets valued at the clean price
    assert ((closed.exit_price * (1 - COST) / closed.entry_price - 1 - closed.net_return).abs() < 1e-3).all()
    daily = multi_result["daily"].set_index(["card_id", "date"])
    for r in closed.head(15).itertuples():
        assert abs(daily.at[(r.card_id, r.exit_date), "clean_price"] - r.exit_price) < 0.01      # exits at the clean price that day
        if r.exit_reason == "stop":
            assert r.exit_price <= r.fair_price_at_entry * (1 - STOP) + 0.01
        if r.exit_reason == "time":
            assert r.days_held >= HOLD_DAYS
    # entry is the price the signal quoted on the entry date, and the card had a setup and no blockers
    sig_by = {i: s.set_index("card_id") for i, s in full["signals"]}
    for r in t.head(15).itertuples():
        s = sig_by[r.entry_i].loc[r.card_id]
        assert bool(s.would_buy) and abs(s.fair_price - r.entry_price) < 1e-3
    # never two positions in the same card at once
    for cid, g in t.groupby("card_id"):
        g = g.sort_values("entry_i")
        ends = (g.entry_i + g.days_held).to_numpy()[:-1]
        assert (g.entry_i.to_numpy()[1:] >= ends).all(), cid


def test_setups_are_graded_and_bad_ones_are_dropped(full, multi_result, multi):
    from cardwatch.signals import SETUPS, evaluate
    from cardwatch.trades import setup_status
    tr = full["summary"]["trading"]
    assert set(tr["setups"]) == set(SETUPS) and all(v["status"] in ("working", "not working", "unproven") for v in tr["setups"].values())
    for v in tr["setups"].values():
        if v.get("trades", 0) < 10:
            assert v["status"] == "unproven"
        if v["status"] == "working":
            assert v["mean_net"] > 0 and v["vs_baseline"] > 0 and v["earlier_half_mean_net"] > 0 and v["later_half_mean_net"] > 0
    assert tr["baseline_buy_anything_that_passes_filters"]["entries"] > 0
    import numpy as np
    dates = np.array(sorted(multi_result["daily"].date.unique()), dtype=object)
    banned = {k: {"status": "not working"} for k in SETUPS}
    sig = evaluate(multi_result["scores"], multi_result["spikes"], multi_result["alerts"], multi["cards"], dates, setup_status=banned)
    assert sig.n_setups.sum() == 0 and not sig.would_buy.any()


def test_tuner_recomputes_scores_and_respects_limits(full):
    import numpy as np
    from cardwatch.games import component_weights
    from cardwatch.score import COMPONENT_W
    from cardwatch.tune import CAP, FLOOR, _shifted, composite, tune
    p = full["panel"]
    for game, g in p.groupby("game_key"):
        again = composite(g, component_weights(COMPONENT_W, game))
        assert np.abs(again - g.overall.to_numpy()).max() < 0.6, game          # same score from stored components
    base = component_weights(COMPONENT_W, "magic")
    lop = {k: (1.0 if k == "cost_to_move" else 0.0) for c in base.values() for k in c}
    w = _shifted(base, lop, 1.0)
    for sub in base:
        assert abs(sum(w[sub].values()) - 1) < 1e-9 and max(w[sub].values()) <= CAP + 1e-9 or len(base[sub]) < 3
        assert all(w[sub][k] >= FLOOR * base[sub][k] * 0.5 for k in base[sub])
    assert w["hard_to_move"]["cost_to_move"] > base["hard_to_move"]["cost_to_move"]
    rep, weights = tune(p)
    assert {g["game"] for g in rep["games"]} == {"one_piece", "magic", "pokemon", "sports"}
    for g in rep["games"]:
        if g["accepted"]:
            assert g["held_back_after"] >= g["held_back_before"] + 0.01 and g["game"] in weights
        else:
            assert g["game"] not in weights


def test_tuned_weights_change_the_score(multi_result, multi):
    import numpy as np
    from cardwatch.games import component_weights
    from cardwatch.score import COMPONENT_W, score_cards
    daily_by = {cid: g.reset_index(drop=True) for cid, g in multi_result["daily"].groupby("card_id", sort=False)}
    dates = np.array(sorted(multi_result["daily"].date.unique()), dtype=object)
    w = component_weights(COMPONENT_W, "magic")
    w["price_is_steady"] = {k: (1.0 if k == "low_volatility" else 0.0) for k in w["price_is_steady"]}
    sc = score_cards(daily_by, multi_result["spikes"], multi["calendar"], dates, multi_result["sales_marked"],
                     multi_result["cards"], weights={"magic": w}).set_index("card_id")
    base = multi_result["scores"].set_index("card_id")
    keys = multi_result["cards"].set_index("card_id").game_key
    for cid in sc.index[:40]:
        vol = json.loads(sc.at[cid, "components"])["price_is_steady"]["low_volatility"]
        if keys[cid] == "magic" and vol is not None:
            assert abs(sc.at[cid, "price_is_steady"] - 100 * vol) < 0.06
        if keys[cid] != "magic":
            assert sc.at[cid, "price_is_steady"] == base.at[cid, "price_is_steady"]


def test_research_commands_and_endpoints(multi_db):
    from cardwatch.cli import main
    c = TestClient(create_app(multi_db))
    assert isinstance(c.get("/positions").json()["would_buy"], list)
    main(["iterate", "--db", multi_db, "--step", "14"])
    tun = c.get("/tuning").json()
    assert len(tun["log"]) >= 1 and set(tun["log"][-1]) >= {"accepted_for", "ic_drawdown_before", "ic_drawdown_after", "setups"}
    assert set(tun["tuned_weights"]) >= set(tun["log"][-1]["accepted_for"])
    assert c.get("/health").json()["ok"]
    setups = c.get("/setups").json()
    assert "baseline_buy_anything_that_passes_filters" in setups
    trades = c.get("/trades?limit=5000").json()
    assert trades and isinstance(trades[0]["setups"], list)
    one = trades[0]
    assert all(t["card_id"] == one["card_id"] for t in c.get(f"/trades?card_id={one['card_id']}").json())
    assert all(one["setups"][0] in t["setups"] for t in c.get(f"/trades?setup={one['setups'][0]}").json())
    assert all(t["status"] == "open" for t in c.get("/trades?status=open").json())
    pump = c.get("/pump?min_score=0&limit=500").json()
    assert pump and pump == sorted(pump, key=lambda r: -r["pump_score"]) and isinstance(pump[0]["pump_reasons"], list)
    assert all(r["game_key"] == "sports" for r in c.get("/pump?min_score=0&game=sports").json())
    card = c.get(f"/cards/{pump[0]['card_id']}").json()
    assert card["signals"]["pump_label"] in ("clean", "frothy", "pumped")
    assert c.get("/positions").json()["setups_tested"] is True
    rules = c.get("/backtest").json()["trading"]["rules"]
    assert rules["selling_cost"] == 0 and rules["buy_at_share_of_fair_value"] == 1 and rules["priced_at"] == "clean price"


def test_buy_below_fair_value_and_selling_cost_are_optional_knobs(full, multi_result):
    """Default is asset valuation: no fee, full fair value. The knobs shift every position by the expected amount."""
    import numpy as np
    from cardwatch.trades import simulate
    daily_by = {cid: g.reset_index(drop=True) for cid, g in multi_result["daily"].groupby("card_id", sort=False)}
    dates = np.array(sorted(multi_result["daily"].date.unique()), dtype=object)
    keys = dict(zip(multi_result["cards"].card_id, multi_result["cards"].game_key))
    plain, _ = simulate(full["signals"], daily_by, dates, keys)
    deal, _ = simulate(full["signals"], daily_by, dates, keys, buy_at=0.8, cost=0.1)
    a = plain[plain.status == "closed"].set_index(["card_id", "entry_i"]); b = deal[deal.status == "closed"].set_index(["card_id", "entry_i"])
    both = a.index.intersection(b.index)
    assert len(both) > 0
    want = (1 + a.loc[both, "net_return"]) * 0.9 / 0.8 - 1
    assert ((b.loc[both, "net_return"] - want).abs() < 2e-3).all()


# ---------------- sentiment from several sources ----------------
def test_tone_reads_card_slang_and_negation():
    from cardwatch.sentiment import tone_of
    assert tone_of("this card is sick, absolute grail")[0] > 0
    assert tone_of("so overpriced, total bubble")[0] < 0
    assert tone_of("honestly not worth it")[0] < 0 and tone_of("not overpriced at all")[0] > 0
    assert tone_of("pulled one today")[0] == 0
    assert tone_of("this got bought out last night")[1] is True and tone_of("pump and dump, avoid")[1] is True
    assert tone_of("great card, sees play everywhere")[1] is False


def test_posts_are_linked_to_the_right_cards():
    from cardwatch.sentiment import CardIndex
    cards = pd.DataFrame({"card_id": ["a", "b", "c", "d", "e"],
                          "name": ["Monkey D. Luffy", "Monkey D. Luffy", "Charizard ex", "Black Lotus", "Sol"],
                          "game": ["One Piece", "One Piece", "Pokemon", "Magic", "Magic"],
                          "set_code": ["OP01", "OP05", "PKM03", "LEA", "X"], "variant": ["", "", "PSA 10", "", ""]})
    ix = CardIndex(cards)
    assert ix.find("is monkey d luffy worth it") == {"a": True, "b": True}           # both printings share the mention
    assert ix.find("the OP05 Monkey D. Luffy is climbing") == {"b": False}           # the set narrows it
    assert ix.find("Charizard ex is everywhere", game="Pokémon") == {"c": False}
    assert ix.find("Charizard ex is everywhere", game="magic") == {}                 # wrong game for that source
    assert ix.find("my sol ring arrived") == {}                                      # 3-letter names are too risky to match
    assert ix.find("charizards exist") == {} and ix.find("nothing here") == {}


def test_one_author_counts_once_and_text_is_not_stored():
    from cardwatch.sentiment import aggregate, link_posts
    cards = pd.DataFrame({"card_id": ["a"], "name": ["Black Lotus"], "game": ["Magic"], "set_code": ["LEA"]})
    posts = pd.DataFrame([
        ("reddit", "1", "2026-12-01", "bob", "Black Lotus is a grail", "magic", "u1", 5),
        ("reddit", "2", "2026-12-01", "bob", "Black Lotus is amazing", "magic", "u2", 1),
        ("reddit", "3", "2026-12-01", "amy", "Black Lotus got bought out, overpriced", "magic", "u3", 0),
        ("forums", "9", "2026-12-01", "bob", "black lotus is great", "magic", "u4", 0),
        ("reddit", "4", "2026-12-01", "zed", "nothing about cards", "magic", "u5", 0),
    ], columns=["source", "post_id", "date", "author", "text", "game", "url", "engagement"])
    linked = link_posts(posts, cards)
    assert len(linked) == 4 and "text" not in linked.columns and "bob" not in set(linked.author)      # hashed, no text
    sent, per = aggregate(linked)
    row = sent.iloc[0]
    assert row.mentions == 4 and row.unique_authors == 3 and row.manip_mentions == 1     # bob once on reddit, once on forums
    assert set(per.source) == {"reddit", "forums"}
    assert per.set_index("source").at["reddit", "unique_authors"] == 2
    again, _ = aggregate(pd.concat([linked, linked]))
    assert again.iloc[0].mentions == 4                                                   # the same post never counts twice


def test_a_failing_source_does_not_stop_the_others():
    from cardwatch.sentiment import POST_COLS, collect
    cards = pd.DataFrame({"card_id": ["a"], "name": ["Black Lotus"], "game": ["Magic"], "set_code": ["LEA"]})

    class Good:
        def fetch(self, since):
            return pd.DataFrame([("forums", "1", "2026-12-02", "amy", "Black Lotus is iconic", "magic", "u", 0)], columns=POST_COLS)

    class Broken:
        def fetch(self, since):
            raise RuntimeError("no credentials")

    class Series:
        is_series = True

        def fetch_series(self, cards, since):
            return pd.DataFrame({"card_id": ["a"], "date": ["2026-12-02"], "search_interest": [42.0]})

    linked, interest, report = collect({}, cards, "2026-12-01", sources={"good": Good(), "bad": Broken(), "trends": Series()})
    by = {r["source"]: r for r in report}
    assert by["good"]["ok"] and not by["bad"]["ok"] and "no credentials" in by["bad"]["error"] and by["trends"]["ok"]
    assert len(linked) == 1 and interest.search_interest.iloc[0] == 42.0 and by["all"]["linked_to_cards"] == 1


def test_sentiment_command_end_to_end(tmp_path, market):
    """Posts in a CSV -> `cardwatch sentiment` -> rescoring picks up per-source chatter and manipulation talk."""
    from cardwatch.cli import main
    db = str(tmp_path / "s.db")
    con = store.connect(db)
    for name, df in market.items():
        if name not in ("sentiment", "sentiment_sources", "search_interest"):
            store.save(con, name, df)
    con.close()
    last = pd.Timestamp(market["listings"].date.max())
    rows = ["source,post_id,date,author,text,game"]
    for d in range(20):
        day = (last - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        rows += [f"reddit,r{d},{day},u{d},Card 0001 is a staple and underrated,one_piece",
                 f"forums,f{d},{day},v{d},picked up Card 0001 - love it,one_piece",
                 f"youtube,y{d},{day},c{d % 3},Card 0001 market watch,one_piece",
                 f"reddit,m{d},{day},w{d},Card 0002 got bought out - total pump,one_piece"]
    (tmp_path / "posts.csv").write_text("\n".join(rows))
    (tmp_path / "cfg.toml").write_text(f'[csv]\npath = "{tmp_path / "posts.csv"}"\n[reddit]\nsubreddits = []\n')
    main(["sentiment", "--db", db, "--config", str(tmp_path / "cfg.toml"), "--since", "2026-01-01"])
    main(["run", "--db", db, "--json"])
    con = store.connect(db)
    sc = store.load(con, "scores").set_index("card_id"); sig = store.load(con, "signals").set_index("card_id")
    posts = store.load(con, "posts"); con.close()
    assert "text" not in posts.columns and len(posts) == 80
    m1, m2 = json.loads(sc.at["OP-0001", "metrics"]), json.loads(sc.at["OP-0002", "metrics"])
    assert set(m1["sources_active"]) == {"reddit", "forums", "youtube"} and m1["mentions_30d"] == 60 and m1["chatter_tone"] > 0
    assert m2["manipulation_talk_30d"] == 20 and m2["sources_active"] == ["reddit"]
    assert any("buyout, pump or manipulation" in r for r in json.loads(sig.at["OP-0002", "pump_reasons"]))
    assert any("buyout, pump or manipulation" in r for r in json.loads(sc.at["OP-0002", "case"])["against"])
    assert sig.at["OP-0002", "pump_score"] > sig.at["OP-0001", "pump_score"]


def test_simulated_market_has_multi_source_chatter(result):
    m = [json.loads(x) for x in result["scores"].metrics]
    assert any(len(x["sources_active"]) >= 2 for x in m) and any(x["search_trend"] is not None for x in m)
    assert all(isinstance(x["sources_rising"], list) for x in m)


# ---------------- sealed product: packs and boxes as assets ----------------
@pytest.fixture(scope="module")
def sealed_market():
    return simulate(n_cards=80, days=120, seed=11, games=("one_piece", "pokemon"), sealed=12)


@pytest.fixture(scope="module")
def sealed_result(sealed_market):
    return run(sealed_market)


def test_rip_value_is_packs_times_expected_contents(sealed_market, sealed_result):
    cards, daily = sealed_result["cards"].set_index("card_id"), sealed_result["daily"]
    sealed = cards[cards.product_type != "single"]
    assert len(sealed) >= 4 and set(sealed.product_type) <= {"pack", "box"}
    last = daily[daily.date == daily.date.max()].set_index("card_id")
    cid = sealed.index[0]
    members = sealed_market["set_contents"].merge(sealed_result["cards"][["card_id", "game_key"]], on="card_id")
    mine = members[(members.set_code == sealed.at[cid, "set_code"]) & (members.game_key == sealed.at[cid, "game_key"])]
    want = sealed.at[cid, "packs"] * sum(r.pull_rate * last.at[r.card_id, "clean_price"] for r in mine.itertuples())
    assert abs(last.at[cid, "rip_value"] - want) < 1e-6
    assert last.loc[cards[cards.product_type == "single"].index, "rip_value"].isna().all()       # singles have no rip value
    packs = sealed[sealed.product_type == "pack"]
    assert (packs.packs == 1).all()


def test_sealed_product_is_scored_and_explained(sealed_result):
    cards = sealed_result["cards"].set_index("card_id")
    sc = sealed_result["scores"].set_index("card_id")
    for cid in cards[cards.product_type != "single"].index:
        m, case = json.loads(sc.at[cid, "metrics"]), json.loads(sc.at[cid, "case"])
        comps = json.loads(sc.at[cid, "components"])
        assert m["product_type"] in ("pack", "box") and m["rip_value"] > 0 and m["sealed_premium"] is not None
        assert abs(m["sealed_premium"] - (sc.at[cid, "clean_price"] / m["rip_value"] - 1)) < 0.01
        assert comps["demand_is_real"]["play_demand"] is None
        text = " ".join(case["for"] + case["against"])
        assert ("opened" in text) and ("in print" in text or "out of print" in text) and "tournament" not in text
        assert 0 <= sc.at[cid, "overall"] <= 100
    single = cards[cards.product_type == "single"].index[0]
    assert json.loads(sc.at[single, "metrics"])["rip_value"] is None


def test_below_rip_value_setup_only_fires_on_cheap_sealed(sealed_result):
    cards = sealed_result["cards"].set_index("card_id")
    sig = sealed_result["signals"].set_index("card_id"); sc = sealed_result["scores"].set_index("card_id")
    for cid in sig.index:
        fired = "below_rip_value" in json.loads(sig.at[cid, "setups"])
        m = json.loads(sc.at[cid, "metrics"])
        assert fired == (cards.at[cid, "product_type"] != "single" and m["sealed_premium"] is not None and m["sealed_premium"] <= -0.15)


def test_product_type_filters_and_collection_split(tmp_path, sealed_market, sealed_result):
    from cardwatch.portfolio import grade_csv
    path = str(tmp_path / "s.db")
    con = store.connect(path)
    for name, df in sealed_market.items():
        store.save(con, name, df)
    con.close()
    run_db(path)
    c = TestClient(create_app(path))
    sealed = c.get("/cards?product_type=sealed&limit=500").json()
    boxes = c.get("/cards?product_type=box&limit=500").json()
    singles = c.get("/cards?product_type=single&limit=500").json()
    assert sealed and all(x["product_type"] != "single" for x in sealed) and all(x["product_type"] == "box" for x in boxes)
    assert len(singles) == 80 and len(sealed) + len(singles) == len(c.get("/cards?limit=500").json())
    assert "box" in c.get("/filters").json()["product_type"] or "pack" in c.get("/filters").json()["product_type"]
    assert all(x["product_type"] != "single" for x in c.get("/screen?product_type=sealed").json())
    rows = "card_id,qty\n" + f"{sealed[0]['card_id']},2\n{singles[0]['card_id']},1\n"
    rep, _ = grade_csv(rows, sealed_result["scores"], sealed_market["cards"])
    assert set(rep["by_product_type"]) == {"single", sealed[0]["product_type"]}
    held = next(h for h in rep["holdings"] if h["card_id"] == sealed[0]["card_id"])
    assert held["rip_value_each"] > 0


def test_web_app_is_served_and_exports_without_account_ids(tmp_path, sealed_market):
    from cardwatch.export import export_snapshot
    path = str(tmp_path / "w.db")
    con = store.connect(path)
    for name, df in sealed_market.items():
        store.save(con, name, df)
    con.close()
    run_db(path)
    r = TestClient(create_app(path)).get("/")
    assert r.status_code == 200 and "<title>cardwatch</title>" in r.text
    info = export_snapshot(path, tmp_path / "site", sample_holdings=8)
    text = (tmp_path / "site" / "snapshot.json").read_text()
    snap = json.loads(text)
    assert (tmp_path / "site" / "index.html").exists() and info["assets"] == len(snap["/cards"])
    assert "buyer_id" not in text and "seller_id" not in text
    row = snap["/cards"][0]; cid = row["card_id"]
    assert "components" not in row and "case" in row and "return_30d" in row["metrics"] and "links" in row
    one_text = (tmp_path / "site" / "a" / f"{cid}.json").read_text(); one = json.loads(one_text)
    assert "buyer_id" not in one_text and "seller_id" not in one_text
    h = one["history"]
    assert len(h["date"]) == len(h["clean"]) == len(h["shown"]) == len(h["ask"]) > 0
    assert one["score"]["components"]["price_is_steady"] and "signals" in one
    assert len(list((tmp_path / "site" / "a").glob("*.json"))) == info["assets"]
    assert len(snap["/pump?min_score=0&limit=20000"]) == info["assets"]
    assert snap["/portfolios/sample"]["grade"] in "ABCDF"


def test_every_asset_links_to_an_official_page_and_a_listing():
    from cardwatch.games import links_for
    op = links_for({"name": "Monkey.D.Luffy", "set_code": "OP05", "game": "One Piece", "subject": "Luffy"})
    assert [l["kind"] for l in op] == ["official", "listing"] and not any(l["exact"] for l in op)
    assert "onepiece-cardgame.com" in op[0]["url"] and "Luffy" in op[0]["url"] and "tcgplayer.com" in op[1]["url"] and "OP05" in op[1]["url"]
    own = links_for({"name": "X", "game": "Magic", "official_url": "https://gatherer.wizards.com/c/1", "listing_url": "javascript:alert(1)"})
    assert own[0] == {"kind": "official", "label": "gatherer.wizards.com", "url": "https://gatherer.wizards.com/c/1", "exact": True}
    assert own[1]["exact"] is False and own[1]["url"].startswith("https://www.tcgplayer.com/")      # unsafe link ignored
    sp = links_for({"name": "A & B Rookie", "set_code": "S1", "game": "Basketball"})
    assert [l["kind"] for l in sp] == ["listing"] and "A+%26+B" in sp[0]["url"]
    box = links_for({"name": "OP05 Booster Box", "set_code": "OP05", "game": "One Piece", "product_type": "box"})
    assert [l["kind"] for l in box] == ["listing"]


def test_card_rows_carry_links(multi_db):
    rows = TestClient(create_app(multi_db)).get("/cards?limit=500").json()
    assert all(any(l["kind"] == "listing" for l in r["links"]) for r in rows)
    assert all(l["url"].startswith("https://") for r in rows for l in r["links"])


def test_card_pictures_come_from_a_named_source_and_only_when_known(multi_db):
    from cardwatch.games import image_for
    assert image_for({"name": "Card 0001", "game": "Magic"}) is None                      # never guessed from a name
    assert image_for({"image_url": "http://plain.example/x.png"}) is None                 # https only
    assert image_for({"image_url": "https://cards.scryfall.io/normal/a.jpg"}) == {"url": "https://cards.scryfall.io/normal/a.jpg", "source": "cards.scryfall.io"}
    assert image_for({"tcgplayer_id": 123456.0})["url"] == "https://product-images.tcgplayer.com/fit-in/437x437/123456.jpg"
    assert image_for({"tcgplayer_id": "12/../x"}) is None
    sf = image_for({"scryfall_id": "0000579f-7b35-4ed3-b44c-db2a538066fe"})
    assert sf["source"] == "Scryfall" and "format=image" in sf["url"]
    rows = TestClient(create_app(multi_db)).get("/cards?limit=5").json()
    assert all(r["image"] is None for r in rows)                                          # simulated cards have no picture


# ---------------- real data: TCGCSV importer (no network; a stand-in server) ----------------
class _Resp:
    def __init__(self, status=200, payload=None, text="", content=b""):
        self.status_code, self._p, self.text, self.content = status, payload, text, content
    def json(self):
        return self._p
    def raise_for_status(self):
        assert self.status_code == 200, self.status_code


class _FakeTCGCSV:
    """Answers the same paths tcgcsv.com does, from a small made-up catalog shaped like the documented one."""
    def __init__(self, tmp, days):
        import py7zr
        self.headers, self.calls, self.stamp = {}, [], "2026-12-30T20:05:56+0000"
        self.cats = [{"categoryId": 1, "name": "Magic", "displayName": "Magic: The Gathering"},
                     {"categoryId": 3, "name": "Pokemon", "displayName": "Pokemon"},
                     {"categoryId": 68, "name": "One Piece Card Game", "displayName": "One Piece Card Game"}]
        self.groups = {68: [{"groupId": 900, "name": "Awakening of the New Era", "abbreviation": "OP05", "categoryId": 68, "modifiedOn": "a"}],
                       3: [{"groupId": 3170, "name": "SWSH12: Silver Tempest", "abbreviation": "SWSH12", "categoryId": 3, "modifiedOn": "a"},
                           {"groupId": 3171, "name": "Empty Set", "abbreviation": "", "categoryId": 3, "modifiedOn": "a"}]}
        card = lambda pid, name, num, rar: {"productId": pid, "name": name, "cleanName": name, "imageUrl": f"https://tcgplayer-cdn.tcgplayer.com/product/{pid}_200w.jpg",
                                            "url": f"https://www.tcgplayer.com/product/{pid}/x", "extendedData": [{"name": "Number", "value": num}, {"name": "Rarity", "value": rar}, {"name": "CardText", "value": "long text"}]}
        box = lambda pid, name: {"productId": pid, "name": name, "cleanName": name, "imageUrl": f"https://tcgplayer-cdn.tcgplayer.com/product/{pid}_200w.jpg",
                                 "url": f"https://www.tcgplayer.com/product/{pid}/x", "extendedData": []}
        self.products = {900: [card(1, "Monkey.D.Luffy (119) (Alternate Art)", "OP05-119", "SEC"), card(2, "Cheap Common", "OP05-001", "C"),
                               box(3, "Awakening of the New Era Booster Box"), box(4, "Awakening of the New Era Booster Pack"),
                               box(5, "OP05 Card Sleeves"), box(6, "Awakening of the New Era Booster Box Case")],
                         3170: [card(451396, "Lugia VSTAR", "139/195", "Ultra Rare"), box(7, "Silver Tempest Elite Trainer Box")], 3171: None}
        base = {1: 300.0, 2: 0.2, 3: 120.0, 4: 6.0, 5: 9.0, 6: 1500.0, 451396: 30.0, 7: 55.0}
        def prices(gid, k):
            out = []
            for p in self.products[gid] or []:
                m = round(base[p["productId"]] * (1 + 0.01 * k), 2)
                out.append({"productId": p["productId"], "lowPrice": round(m * 0.8, 2), "midPrice": round(m * 1.1, 2), "highPrice": 9999.0,
                            "marketPrice": m, "directLowPrice": None, "subTypeName": "Normal"})
            if gid == 3170:
                out.append({"productId": 451396, "lowPrice": 40.0, "midPrice": 50.0, "highPrice": 60.0, "marketPrice": None, "directLowPrice": None, "subTypeName": "Reverse Holofoil"})
            return {"success": True, "errors": [], "results": out}
        self.prices_now = lambda gid: prices(gid, days)
        self.archives = {}
        for k in range(days):
            day = (pd.Timestamp("2026-12-30") - pd.Timedelta(days=days - k)).strftime("%Y-%m-%d")
            if k == 2:
                continue                                  # a day with no archive
            src = tmp / "arc" / day
            for cat, gs in self.groups.items():
                for g in gs:
                    if self.products[g["groupId"]]:
                        f = src / str(cat) / str(g["groupId"]) / "prices"; f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_text(json.dumps(prices(g["groupId"], k)))
            z = tmp / f"{day}.7z"
            with py7zr.SevenZipFile(z, "w", filters=[{"id": py7zr.FILTER_PPMD, "order": 6, "mem": 24}]) as a:
                a.writeall(src, day)
            self.archives[day] = z.read_bytes()

    def get(self, url, timeout=None):
        path = url.replace("https://tcgcsv.com", ""); self.calls.append(path)
        if path == "/last-updated.txt":
            return _Resp(text=self.stamp)
        if path == "/tcgplayer/categories":
            return _Resp(payload={"results": self.cats})
        m = re.fullmatch(r"/tcgplayer/(\d+)/groups", path)
        if m:
            return _Resp(payload={"results": self.groups.get(int(m.group(1)), [])})
        m = re.fullmatch(r"/tcgplayer/(\d+)/(\d+)/(products|prices)", path)
        if m:
            gid = int(m.group(2))
            if self.products[gid] is None:
                return _Resp(status=404)
            return _Resp(payload={"results": self.products[gid]} if m.group(3) == "products" else self.prices_now(gid))
        m = re.fullmatch(r"/archive/tcgplayer/prices-(\d{4}-\d{2}-\d{2})\.ppmd\.7z", path)
        if m:
            return _Resp(content=self.archives[m.group(1)]) if m.group(1) in self.archives else _Resp(status=404)
        raise AssertionError(path)


def test_tcgcsv_import_brings_real_names_pictures_links_and_history(tmp_path):
    import re as _re
    globals().setdefault("re", _re)
    from cardwatch import tcgcsv
    fake = _FakeTCGCSV(tmp_path, days=70)
    client = tcgcsv.Client(session=fake, pause=0)
    tables, source = tcgcsv.sync(tmp_path / "data", games=("one_piece", "pokemon"), top=10, sealed_top=10, min_price=5.0, days=90, client=client, log=lambda *a: None)
    assert fake.headers["User-Agent"].startswith("cardwatch/")
    cards = tables["cards"].set_index("card_id")
    luffy = cards.loc["tcg1-normal"]
    assert luffy["name"] == "Monkey.D.Luffy (119) (Alternate Art)" and luffy["subject"] == "Monkey.D.Luffy" and luffy["game"] == "One Piece"
    assert luffy["set_code"] == "OP05" and luffy["rarity"] == "SEC" and luffy["product_type"] == "single"
    assert luffy["image_url"].endswith("/1_200w.jpg") and luffy["listing_url"] == "https://www.tcgplayer.com/product/1/x"
    types = cards["product_type"].to_dict()
    assert types["tcg3-normal"] == "box" and types["tcg4-normal"] == "pack" and types["tcg6-normal"] == "case" and types["tcg7-normal"] == "sealed"
    assert "tcg2-normal" not in cards.index            # under the price floor
    assert "tcg5-normal" not in cards.index            # sleeves are not an asset
    assert "tcg451396-reverse-holofoil" not in cards.index      # no market price, so nothing to follow
    q = tables["quotes"]; lq = q[q.card_id == "tcg1-normal"].sort_values("date")
    assert len(lq) == 70 and lq.date.max() == "2026-12-30" and source["as_of"] == "2026-12-30"       # 69 archive days (one missing) + today
    assert abs(lq.low_ask.iloc[-1] / lq.market.iloc[-1] - 0.8) < 0.01 and abs(lq.mid_ask.iloc[-1] / lq.market.iloc[-1] - 1.1) < 0.01
    archive_calls = [c for c in fake.calls if c.startswith("/archive/")]
    assert len(archive_calls) == 90 and len(set(archive_calls)) == 90      # each past day asked for exactly once

    # a second sync on the same day asks for the timestamp and nothing else: no catalog, no archive, ever again
    fake.calls.clear()
    tcgcsv.sync(tmp_path / "data", games=("one_piece", "pokemon"), top=10, sealed_top=10, days=90, client=client, log=lambda *a: None)
    assert fake.calls == ["/last-updated.txt"]

    # the next day: prices for every set, products only for a set that changed, still no archive
    fake.calls.clear(); fake.stamp = "2026-12-31T20:05:00+0000"; fake.groups[68][0]["modifiedOn"] = "b"
    t2, _ = tcgcsv.sync(tmp_path / "data", games=("one_piece", "pokemon"), top=10, sealed_top=10, days=90, client=client, log=lambda *a: None)
    assert sum(c.endswith("/products") for c in fake.calls) == 1 and not any(c.startswith("/archive/") for c in fake.calls)
    assert t2["quotes"].date.max() == "2026-12-31"

    res = run(t2)
    sc = res["scores"].set_index("card_id")
    assert res["scorecard"]["price_only"] and sc.loc["tcg1-normal", "clean_price"] > 300
    from cardwatch.games import image_for, links_for
    row = {**res["cards"].set_index("card_id").loc["tcg1-normal"].to_dict()}
    assert image_for(row)["source"] == "tcgplayer-cdn.tcgplayer.com"
    ln = {l["kind"]: l for l in links_for(row)}
    assert ln["listing"]["exact"] and ln["listing"]["url"].endswith("/product/1/x") and "Monkey.D.Luffy" in ln["official"]["url"]


def test_price_only_model_on_known_events():
    """Prices only, with planted events: bought-out listings and unwinding pumps get flagged, real moves and quiet cards do not."""
    import numpy as np
    from cardwatch.ingest import from_price_history
    from cardwatch.score import score_cards
    from cardwatch.signals import evaluate
    from cardwatch.simulate import simulate_price_only
    hist, truth = simulate_price_only(300, 120, seed=11)
    res = run(from_price_history(hist))
    sp = res["spikes"].merge(truth[["card_id", "kind", "day"]], on="card_id")
    sp = sp[(sp.day_index - sp.day).between(-2, 25)]
    by = sp.groupby("kind").label.agg(lambda s: (s == "manufactured").mean())
    assert by["ask_spike"] >= 0.9 and by["real_move"] <= 0.1
    dates = np.array(sorted(res["daily"].date.unique()), dtype=object)
    daily_by = {cid: g.reset_index(drop=True) for cid, g in res["daily"].groupby("card_id", sort=False)}
    cal = pd.DataFrame(columns=["card_id", "date", "kind", "probability", "note"])
    rows = []
    for off in (5, 16):
        for i in sorted(set((truth.day.dropna() + off).astype(int))):
            sc = score_cards(daily_by, res["spikes"], cal, dates, res["sales_marked"], res["cards"], asof_i=i)
            sig = evaluate(sc, res["spikes"], res["alerts"], res["cards"], dates, asof_i=i).set_index("card_id")
            rows += [(off, t.kind, sig.at[t.card_id, "pump_score"]) for t in truth[(truth.day + off) == i].itertuples()]
            rows += [(off, "none", sig.at[t.card_id, "pump_score"]) for t in truth[truth.kind == "none"].head(40).itertuples()]
    p = pd.DataFrame(rows, columns=["after", "kind", "pump"])
    flagged = p.assign(f=p.pump >= 35).groupby(["kind", "after"]).f.mean()
    assert flagged["ask_spike", 5] >= 0.9                     # cheapest copies bought out: caught within days
    assert flagged["pump_dump", 16] >= 0.8                    # a pump that is unwinding: caught once it gives back
    assert flagged["real_move", 5] <= 0.2 and flagged["real_move", 16] <= 0.1
    assert flagged["none", 5] <= 0.02 and flagged["none", 16] <= 0.02
    test_price_only_model_on_known_events.table = flagged


# ---------------- sentiment: short names, set names and Wikipedia attention ----------------
def _named_cards():
    row = lambda i, name, game, code, subject, kind="single": dict(card_id=i, name=name, game=game, set_code=code, subject=subject,
                                                                   variant="Foil" if kind == "single" else "Sealed", product_type=kind)
    return pd.DataFrame([row("a", "Monkey.D.Luffy (119) (Alternate Art)", "One Piece", "OP05", "Monkey.D.Luffy"),
                         row("b", "Monkey.D.Luffy (119)", "One Piece", "OP05", "Monkey.D.Luffy"),
                         row("c", "Monkey.D.Luffy (SP)", "One Piece", "OP07", "Monkey.D.Luffy"),
                         row("e", "Evolving Skies Booster Box", "Pokémon", "EVS", "", "box"),
                         row("f", "Opt", "Magic: The Gathering", "DOM", "Opt")])


def test_posts_link_by_the_name_people_type_not_only_the_catalog_name():
    from cardwatch.sentiment import CardIndex
    ix = CardIndex(_named_cards())
    assert ix.find("Monkey D. Luffy alt art is going crazy", "one_piece") == {"a": False}      # the version narrows it
    assert ix.find("the monkey d luffy from OP07", "one_piece") == {"c": False}                # the set narrows it
    assert set(ix.find("monkey d luffy prices", "one_piece")) == {"a", "b", "c"}               # shared by all printings
    assert ix.find("evolving skies is drying up", "pokemon") == {"e": False}                   # set talk reaches its box
    assert ix.find("I opt to sell", "magic") == {}                                             # too short to trust


def test_wikipedia_attention_goes_to_every_single_of_the_character():
    from cardwatch.sentiment import WikipediaSource

    class Resp:
        def __init__(self, code, items): self.status_code, self._items = code, items
        def json(self): return {"items": self._items}

    class Session:
        def get(self, url, **kw):
            assert "Monkey_D._Luffy" in url or "Opt" in url
            return Resp(200, [{"timestamp": f"2026122{i}00", "views": 1000 + 500 * i} for i in range(5)]) if "Luffy" in url else Resp(404, [])

    assert WikipediaSource.title("Umbreon V") == "Umbreon" and WikipediaSource.title("Monkey.D.Luffy") == "Monkey D. Luffy"
    df = WikipediaSource(session=Session(), pause=0).fetch_series(_named_cards(), "2026-12-20")
    assert set(df.card_id) == {"a", "b", "c"} and df.search_interest.max() == 100.0 and len(df) == 15
