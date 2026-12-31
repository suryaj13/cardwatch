"""The saved page (docs/, `cardwatch export-ui`) grades collections in the browser with a JavaScript port of
portfolio.py that lives in web/index.html. These tests run both on the same collections and compare the reports."""
import json
import math
import shutil
import subprocess
import pytest
from cardwatch import store
from cardwatch.api import WEB
from cardwatch.export import export_snapshot
from cardwatch.pipeline import run_db
from cardwatch.portfolio import grade_csv
from cardwatch.simulate import simulate

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node to run the page's grading code")

RUNNER = """
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const src = html.slice(html.indexOf('/* grade:start'), html.indexOf('/* grade:end */'));
const Grade = new Function(src + '; return Grade;')();
const snap = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = JSON.parse(fs.readFileSync(process.argv[4], 'utf8')).map(csv => {
  try { return Grade.csv(csv, snap['/cards?limit=500&offset=0'], snap['/portfolio-config']); }
  catch (e) { return {error: e.message}; }
});
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("site")
    db = str(d / "m.db")
    con = store.connect(db)
    for name, df in simulate(n_cards=80, days=130, seed=5).items():
        store.save(con, name, df)
    con.close()
    run_db(db)
    export_snapshot(db, d / "out", sample_holdings=8)
    con = store.connect(db)
    scores, cards = store.load(con, "scores"), store.load(con, "cards")
    con.close()
    return {"dir": d, "scores": scores, "cards": cards}


def collections(cards):
    c = cards.reset_index(drop=True)
    by_id = "card_id,qty,cost\n" + "\n".join(f"{r.card_id},{1 + i % 4},{3.5 * (i + 1):.2f}" for i, r in enumerate(c.head(24).itertuples()))
    q = lambda v: '"' + str(v).replace('"', '""') + '"'
    by_name = "\ufeffProduct Name,Set,Category,Quantity,Average Cost Paid,Grade\r\n" + "\r\n".join(
        f"{q(r.name)},{r.set_code},{r.game},{1 + i % 3},{q('$1,2' + str(i) + '.50') if i % 3 else ''},{'PSA 10' if i % 4 == 0 else 'Near Mint'}"
        for i, r in enumerate(c.iloc[10:40].itertuples())) + "\r\n\r\nNot A Real Card,XX99,Magic,2,1.00,\r\n,,,3,,\r\n"
    twice = by_name.replace("\ufeff", "") + f"{q(c.name[12])},{c.set_code[12]},{c.game[12]},5,9.99,Damaged\r\n"
    lumpy = "id,count\n" + f"{c.card_id[0]},500\n" + "\n".join(f"{i},1" for i in c.card_id[1:12])
    one_game = "name,set,game,qty\n" + "\n".join(f"{r.name.upper()},{r.set_code} extra words,{r.game},abc" for r in c[c.game == c.game[0]].head(9).itertuples())
    names_only = "Card Name,Quantity\n" + "\n".join(f"{n},2" for n in c.name.head(30))
    return [by_id, by_name, twice, lumpy, one_game, names_only, "name,qty\nNobody Has This,1\n", "foo,bar\n1,2\n"]


def same(a, b, path=""):
    nothing = lambda v: v is None or (isinstance(v, float) and math.isnan(v))
    if nothing(a) or nothing(b):
        assert nothing(a) and nothing(b), f"{path}: {a!r} != {b!r}"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: lengths {len(a)} and {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert isinstance(b, (int, float)) and abs(a - b) <= 0.011 + 1e-6 * abs(a), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def in_page(site, texts):
    (site["dir"] / "runner.js").write_text(RUNNER)
    (site["dir"] / "in.json").write_text(json.dumps(texts))
    run = subprocess.run([NODE, str(site["dir"] / "runner.js"), str(WEB / "index.html"), str(site["dir"] / "out" / "snapshot.json"),
                          str(site["dir"] / "in.json")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout)


def test_browser_grading_matches_python(site):
    texts = collections(site["cards"])
    browser = in_page(site, texts)
    graded = 0
    for i, (text, js) in enumerate(zip(texts, browser)):
        try:
            py, _ = grade_csv(text, site["scores"], site["cards"])
        except ValueError:
            assert "error" in js, f"collection {i}: Python refuses this file, the page graded it"
            continue
        assert "error" not in js, f"collection {i}: {js.get('error')}"
        same(json.loads(json.dumps(py, default=lambda o: o.item())), js, f"collection {i}")
        graded += bool(py["holdings"])
    assert graded >= 6       # the comparison above is empty unless real reports came back


def test_page_refuses_a_row_with_too_many_fields(site):
    # An unquoted comma in a value shifts every later column, so the page stops and says which line.
    rep = in_page(site, ["name,qty\n" + f"{site['cards'].name.iloc[0]},1,extra\n"])[0]
    assert "line 2" in rep["error"]


def test_snapshot_carries_what_the_page_grades_with(site):
    snap = json.loads((site["dir"] / "out" / "snapshot.json").read_text())
    cfg = snap["/portfolio-config"]
    assert set(cfg) == {"aliases", "blend", "grades", "sub_scores", "game_aliases", "profiles"}
    assert "default" in cfg["profiles"] and abs(sum(cfg["blend"].values()) - 1) < 1e-9
    row = snap["/cards?limit=500&offset=0"][0]
    for field in ("card_id", "name", "set_code", "game_key", "clean_price", "naive_price", "overall", "grade", "metrics", "case"):
        assert field in row, field
