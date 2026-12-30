import json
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
    return simulate(n_cards=60, days=130, seed=3, games=("one_piece",))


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
    assert set(games) == {"one_piece", "magic", "pokemon", "sports"} and all(g["cards"] == 20 for g in games.values())
    pk = c.get("/cards?game=Pokémon&limit=500").json()
    assert len(pk) == 20 and all(x["game_key"] == "pokemon" for x in pk)
    f = c.get("/filters?game=sports").json()
    assert f["variant"] and all(v in ("Raw", "PSA 9", "PSA 10", "BGS 9.5") for v in f["variant"])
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
    assert res["basket"]["top_band_net_of_costs"] <= res["basket"]["top_band_gross"] + 1e-9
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
    assert "no listing data" in sc["flags"].iloc[0]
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
