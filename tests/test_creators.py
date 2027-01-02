"""Following YouTube channels (sentiment.YouTubeSource) and checking what the assets they named did afterwards
(creators.py). The YouTube API is replaced by a stand-in: the real one is not reachable from the tests."""
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from cardquant import store
from cardquant.api import create_app
from cardquant.creators import MIN_CALLS, calls, measure, report
from cardquant.sentiment import YouTubeSource, channel_key, collect

TODAY = pd.Timestamp.now().normalize()
day = lambda back: (TODAY - pd.Timedelta(days=back)).strftime("%Y-%m-%d")

CARDS = pd.DataFrame({"card_id": [f"c{i}" for i in range(12)],
                      "name": ["Blue Dragon Ace", "Silver Harbor Nami", "Red Tide Zoro"] + [f"Quiet Card {i}" for i in range(3, 12)],
                      "game": ["One Piece"] * 12, "set_code": ["OP01"] * 12, "variant": ["raw"] * 12})


class FakeTube:
    """Two channels. Videos are (id, days ago, title, description)."""
    VIDEOS = {"UU_good": [("v1", 50, "Why Blue Dragon Ace is undervalued", "a great pick up"),
                          ("v2", 40, "Silver Harbor Nami market watch", ""),
                          ("v3", 300, "An old video about Red Tide Zoro", "")],        # older than channel_days
              "UU_hype": [("v4", 45, "Red Tide Zoro is going to the moon", "buyout incoming")]}

    def __init__(self):
        self.calls = []

    def __call__(self, path, params):
        self.calls.append((path, dict(params)))
        if path == "channels":
            if params.get("forHandle") == "@good" or params.get("id") == "UC_good":
                return {"items": [{"id": "UC_good", "snippet": {"title": "Good Calls TV"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU_good"}}}]}
            if params.get("id") == "UC_hype":
                return {"items": [{"id": "UC_hype", "snippet": {"title": "Hype Zone"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU_hype"}}}]}
            return {"items": []}
        if path == "search" and params.get("type") == "channel":
            return {"items": [{"id": {"channelId": "UC_hype"}, "snippet": {"title": "Hype Zone"}}]} if params["q"] == "Hype Zone" else {"items": []}
        if path == "playlistItems":
            return {"items": [{"contentDetails": {"videoId": v, "videoPublishedAt": day(back) + "T10:00:00Z"},
                               "snippet": {"title": t, "description": d, "publishedAt": day(back) + "T10:00:00Z"}}
                              for v, back, t, d in self.VIDEOS[params["playlistId"]]]}
        if path == "videos":
            return {"items": [{"id": v, "statistics": {"viewCount": "1000"}} for v in params["id"].split(",")]}
        if path == "search":
            return {"items": [{"id": {"videoId": "v1"}, "snippet": {"title": "dup", "description": "", "publishedAt": day(50) + "T00:00:00Z", "channelId": "UC_good"}},
                              {"id": {"videoId": "v9"}, "snippet": {"title": "Quiet Card 5 review", "description": "", "publishedAt": day(5) + "T00:00:00Z", "channelId": "UC_other"}}]}
        raise AssertionError(path)


CHANNELS = [{"name": "Good Calls", "handle": "@good", "game": "one_piece"}, {"name": "Hype Zone", "game": ""}, {"name": "Nobody Home", "game": ""}]


def source(tmp_path, **kw):
    tube = FakeTube()
    return YouTubeSource(channels=CHANNELS, queries=[{"q": "one piece", "game": "one_piece"}], cache=str(tmp_path / "ch.json"), get=tube, **kw), tube


def test_channels_are_resolved_read_and_remembered(tmp_path):
    src, tube = source(tmp_path)
    df = src.fetch(day(14))
    assert set(df["post_id"]) == {"v1", "v2", "v4", "v9"}           # the 300-day-old video is out; the search's copy of v1 is not doubled
    assert df.set_index("post_id").at["v1", "author"] == "UC_good" and pd.isna(df.set_index("post_id").at["v4", "game"])
    d = {x["name"]: x for x in src.details}
    assert d["Good Calls"]["title"] == "Good Calls TV" and d["Good Calls"]["videos"] == 2 and d["Good Calls"]["key"] == channel_key("UC_good")
    assert d["Hype Zone"]["id"] == "UC_hype" and not d["Nobody Home"]["ok"]
    searched = [c for c in tube.calls if c[0] == "search" and c[1].get("type") == "channel"]
    assert [c[1]["q"] for c in searched] == ["Hype Zone", "Nobody Home"]      # a handle needs no search
    src2, tube2 = source(tmp_path)
    src2.fetch(day(14))
    assert not [c for c in tube2.calls if c[0] == "channels"]                   # ids come from the cache file the second time
    assert "UC_good" in json.dumps(json.loads((tmp_path / "ch.json").read_text()))


def test_transcripts_are_read_once_and_add_what_was_said(tmp_path):
    heard = []
    said = lambda vid: heard.append(vid) or ("we also talk about Quiet Card 7" if vid == "v2" else "")
    src, _ = source(tmp_path, transcripts=True, transcript=said)
    linked, _, rep = collect({}, CARDS, day(14), sources={"youtube": src})
    assert sorted(heard) == ["v1", "v2", "v4"]
    assert "c7" in set(linked[linked["post_id"] == "v2"]["card_id"])           # found only in what was said
    assert [r for r in rep if r["source"] == "youtube"][0]["details"][0]["transcripts"] == 1
    src2, _ = source(tmp_path, transcripts=True, transcript=said)
    src2.fetch(day(14))
    assert sorted(heard) == ["v1", "v2", "v4"]                                   # not asked for again


def market(rng, days=130):
    """Flat prices with noise. c0 rises 40% after day -50 and holds; c2 jumps 30% after day -45 and is back by day -5."""
    dates = [day(b) for b in range(days, -1, -1)]
    rows = []
    for i, cid in enumerate(CARDS["card_id"]):
        for k, d in enumerate(dates):
            back = days - k
            p = 10 + i
            if cid == "c0" and back < 50:
                p *= 1 + 0.4 * min(1, (50 - back) / 20)
            if cid == "c2" and back < 45:
                p *= 1 + 0.3 * max(0, 1 - abs((45 - back) - 8) / 8) if (45 - back) <= 16 else 1
            rows.append((cid, d, p * (1 + rng.normal(0, 0.002))))
    return pd.DataFrame(rows, columns=["card_id", "date", "clean_price"])


def test_calls_are_measured_against_the_same_games_market(tmp_path):
    src, _ = source(tmp_path)
    linked, _, _ = collect({}, CARDS, day(14), sources={"youtube": src})
    daily = market(np.random.default_rng(0))
    called = calls(linked, src.details)
    assert set(zip(called["channel"], called["card_id"])) == {("Good Calls", "c0"), ("Good Calls", "c1"), ("Hype Zone", "c2")}
    m = measure(called, daily, CARDS).set_index("card_id")
    assert m.at["c0", "fwd_30"] == pytest.approx(0.40, abs=0.02) and m.at["c0", "excess_30"] > 0.3 and m.at["c0", "beat_30"] == 1   # rose and held
    assert abs(m.at["c1", "fwd_30"]) < 0.02 and abs(m.at["c1", "excess_30"]) < 0.06        # did nothing
    assert m.at["c2", "excess_7"] > 0.2 and abs(m.at["c2", "fwd_30"]) < 0.02   # jumped, then gave it all back
    assert np.isnan(m.at["c0", "excess_60"])                                    # 60 days have not passed: not counted
    r = report(linked, daily, CARDS, src.details)
    good = [c for c in r["channels"] if c["channel"] == "Good Calls"][0]
    assert good["assets_named"] == 2 and good["horizons"]["30"]["calls"] == 2
    assert "too few calls" in good["horizons"]["30"]["verdict"] and str(MIN_CALLS) in good["horizons"]["30"]["verdict"]
    assert r["not_found"] == [{"name": "Nobody Home", "error": "channel not found"}]
    assert r["fresh"] == []                                                      # nothing was first named in the last three weeks


def test_a_verdict_needs_enough_calls_and_fresh_names_are_listed():
    rng = np.random.default_rng(1)
    cards = pd.DataFrame({"card_id": [f"k{i}" for i in range(60)], "name": [f"Asset Number {i}" for i in range(60)], "game": "Pokemon"})
    dates = [day(b) for b in range(100, -1, -1)]
    daily = pd.DataFrame([(c, d, (20 + i) * (1 + (0.25 * min(1, max(0, (70 - (100 - k)) / 30)) if i < 15 else 0)) * (1 + rng.normal(0, 0.002)))
                          for i, c in enumerate(cards["card_id"]) for k, d in enumerate(dates)], columns=["card_id", "date", "clean_price"])
    chans = [{"name": "Sharp", "key": channel_key("UC_s"), "ok": True}, {"name": "Noise", "key": channel_key("UC_n"), "ok": True}]
    post = lambda ch, cid, back, n: ("youtube", f"{ch}{n}", day(back), channel_key(ch), cid, 0.5, False, 10.0, "https://youtube.com/watch?v=x", False)
    rows = [post("UC_s", f"k{i}", 70, i) for i in range(12)] + [post("UC_n", f"k{i}", 70, i) for i in (12, 13, 14, *range(20, 29))] + [post("UC_n", "k40", 3, 99)]
    posts = pd.DataFrame(rows, columns=["source", "post_id", "date", "author", "card_id", "tone", "manipulation_talk", "engagement", "url", "shared_name"])
    r = report(posts, daily, cards, chans, scores=pd.DataFrame({"card_id": ["k40"], "overall": [71.0]}),
               signals=pd.DataFrame({"card_id": ["k40"], "pump_label": ["pumped"]}))
    by = {c["channel"]: c for c in r["channels"]}
    assert by["Sharp"]["horizons"]["30"]["verdict"] == "named assets went on to beat their market" and by["Sharp"]["horizons"]["30"]["beat_market"] == 1
    assert by["Noise"]["horizons"]["30"]["verdict"] == "no clear edge either way"      # a quarter of its picks rose, like the market
    [f] = r["fresh"]
    assert f["card_id"] == "k40" and f["channels"] == ["Noise"] and f["overall"] == 71 and "price already reads as pumped" in f["notes"]


def test_the_api_serves_the_report(tmp_path):
    db = str(tmp_path / "m.db")
    src, _ = source(tmp_path)
    linked, _, _ = collect({}, CARDS, day(14), sources={"youtube": src})
    con = store.connect(db)
    store.save(con, "cards", CARDS); store.save(con, "daily", market(np.random.default_rng(0)))
    c = TestClient(create_app(db))
    assert c.get("/creators").status_code == 503                                 # nothing followed yet
    store.save(con, "posts", linked); store.save_meta(con, "youtube_channels", src.details); con.close()
    r = c.get("/creators").json()
    assert r["followed"] == 2 and r["calls"] == 3 and {x["channel"] for x in r["channels"]} == {"Good Calls", "Hype Zone"}


def test_naming_assets_at_random_earns_no_verdict():
    """Card returns are lopsided: most assets sit still and a few run. Random picks must not look like skill."""
    rng = np.random.default_rng(5)
    n, days = 400, 100
    cards = pd.DataFrame({"card_id": [f"r{i}" for i in range(n)], "name": [f"Random Asset {i}" for i in range(n)], "game": "Magic"})
    dates = [day(b) for b in range(days, -1, -1)]
    drift = np.where(rng.random(n) < 0.12, rng.lognormal(-1.0, 0.8, n), rng.normal(0, 0.01, n))      # 12% of assets run, the rest do nothing
    daily = pd.DataFrame([(c, d, 10 * (1 + drift[i] * k / days)) for i, c in enumerate(cards["card_id"]) for k, d in enumerate(dates)],
                         columns=["card_id", "date", "clean_price"])
    verdicts, excess, beat = [], [], []
    for trial in range(20):
        picks = rng.choice(n, 40, replace=False)
        posts = pd.DataFrame([("youtube", f"t{trial}-{j}", day(int(rng.integers(35, 95))), channel_key("UC_r"), f"r{i}", 0.0, False, 1.0, "u", False)
                              for j, i in enumerate(picks)],
                             columns=["source", "post_id", "date", "author", "card_id", "tone", "manipulation_talk", "engagement", "url", "shared_name"])
        s = report(posts, daily, cards, [{"name": "Random", "key": channel_key("UC_r"), "ok": True}])["channels"][0]["horizons"]["30"]
        verdicts.append(s["verdict"]); excess.append(s["mean_excess"]); beat.append(s["beat_market"])
    assert sum(v != "no clear edge either way" for v in verdicts) <= 2          # the odd false alarm, not a habit
    assert abs(np.mean(excess)) < 0.01 and abs(np.mean(beat) - 0.5) < 0.05


def test_a_name_search_must_return_the_channel_that_was_asked_for(tmp_path):
    from cardquant.sentiment import same_channel
    assert same_channel("CollectPokemon", "Collect Pokemon") and same_channel("SlabStox", "SlabStox Sports Cards")
    assert same_channel("Legend Collects", "Deus Legend Collects") and same_channel("Daily Dose of One Piece TCG", "Daily Dose Of TCG")
    assert not same_channel("MTG Fast Finance", "Caleb Hammer") and not same_channel("Alpha Investments", "Alpha Gaming")

    class Wrong(FakeTube):
        def __call__(self, path, params):
            if path == "search" and params.get("type") == "channel":
                return {"items": [{"id": {"channelId": "UC_hype"}, "snippet": {"title": "Somebody Else"}}]}
            return super().__call__(path, params)
    src = YouTubeSource(channels=[{"name": "Hype Zone", "game": ""}], cache=str(tmp_path / "ch.json"), get=Wrong())
    src.fetch(day(14))
    assert src.details == [{"name": "Hype Zone", "ok": False, "error": "channel not found"}]


def test_a_channel_that_is_dropped_or_was_the_wrong_one_is_forgotten(tmp_path):
    cache = tmp_path / "ch.json"
    cache.write_text(json.dumps({"MTG Fast Finance": {"id": "UC_wrong", "title": "Caleb Hammer", "uploads": "UU_wrong"},
                                 "Old Channel": {"id": "UC_old", "title": "Old Channel", "uploads": "UU_old"},
                                 "@good": {"id": "UC_good", "title": "Good Calls TV", "uploads": "UU_good"}, "_transcribed": []}))
    tube = FakeTube()
    src = YouTubeSource(channels=[{"name": "Good Calls", "handle": "@good", "game": "one_piece"}, {"name": "MTG Fast Finance", "game": "magic"}],
                        cache=str(cache), get=tube)
    src.fetch(day(14))
    assert sorted(src.retired) == sorted([channel_key("UC_wrong"), channel_key("UC_old")])
    assert set(json.loads(cache.read_text())) == {"@good", "_transcribed"}      # the wrong match is not kept
    assert {d["name"]: d["ok"] for d in src.details} == {"Good Calls": True, "MTG Fast Finance": False}


def test_a_day_without_quota_keeps_the_channels_and_what_they_returned(tmp_path):
    class Quota(FakeTube):
        def __init__(self, block):
            super().__init__(); self.block = block

        def __call__(self, path, params):
            if path in self.block and not (path == "search" and params.get("type") == "channel"):
                raise RuntimeError("429 Too Many Requests")
            return super().__call__(path, params)
    kw = dict(channels=CHANNELS[:2], queries=[{"q": "one piece", "game": "one_piece"}], cache=str(tmp_path / "ch.json"))
    first = YouTubeSource(get=Quota(set()), **kw); first.fetch(day(14))
    assert all(d["ok"] and not d.get("stale") for d in first.details)
    # searches are out of quota: the channels' videos are still returned
    src = YouTubeSource(get=Quota({"search"}), **kw)
    df = src.fetch(day(14))
    assert set(df["post_id"]) == {"v1", "v2", "v4"} and src.failed == ["one piece: RuntimeError"]
    assert all(d["ok"] and not d.get("stale") for d in src.details)
    # everything is out of quota: nothing new, but the channels are still followed, so their stored videos keep counting
    src = YouTubeSource(get=Quota({"search", "playlistItems", "videos", "channels"}), **kw)
    df = src.fetch(day(14))
    assert df.empty and [(d["name"], d["ok"], d["stale"], d["key"]) for d in src.details] == [
        ("Good Calls", True, "RuntimeError", channel_key("UC_good")), ("Hype Zone", True, "RuntimeError", channel_key("UC_hype"))]
    linked, _, rep = collect({}, CARDS, day(14), sources={"youtube": src})
    assert [r for r in rep if r["source"] == "youtube"][0]["ok"]
