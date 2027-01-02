"""The page counts visits and what people do (the `usage` block in web/index.html, stored by supabase/schema.sql).
These run the block's pure functions in node: what a row holds, where a visit came from, what counts as a search."""
import json
import re
import shutil
import subprocess
from pathlib import Path
import pytest
from cardwatch.api import WEB

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node to run the page's usage code")
HTML = (WEB / "index.html").read_text()

RUNNER = """
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const src = html.slice(html.indexOf('/* usage:start'), html.indexOf('/* usage:end */'));
const U = new Function(src + '; return Usage;')();
const D = {device: 'd', visit: 'v', app: 'web-1', at: 0};
const f0 = {q: '', game: '', type: '', grade: '', pump: '', min: '', max: '', score: '', set: '', rarity: '', watch: false};
process.stdout.write(JSON.stringify({
  events: U.EVENTS,
  tagged: U.visitProps({loc: 'https://x.dev/cards/?src=reddit-onepiece#screen', ref: 'https://www.reddit.com/r/OnePieceTCG/comments/abc', width: 390, count: 2}),
  utm: U.visitProps({loc: 'https://x.dev/?utm_source=linkedin&utm_medium=post', ref: '', width: 1440}),
  self: U.visitProps({loc: 'https://x.dev/a', ref: 'https://x.dev/b', width: 800}),
  row: U.row('card_view', {card: 'OP-0001', n: 1.23456, ok: true, none: null, blank: '', long: 'x'.repeat(200)}, D),
  unknown: U.row('hands', {}, D),
  typed: U.filterEvents(f0, {...f0, q: '  Luffy '}, 12),
  one_letter: U.filterEvents(f0, {...f0, q: 'l'}, 900),
  picked: U.filterEvents(f0, {...f0, game: 'onepiece', pump: 'pumped'}, 7),
  cleared: U.filterEvents({...f0, game: 'onepiece'}, f0, 500),
  same: U.filterEvents({...f0, q: 'luffy'}, {...f0, q: 'Luffy'}, 12),
  bots: [U.isBot('Mozilla/5.0 (compatible; Googlebot/2.1)', false), U.isBot('Mozilla/5.0 Chrome/140', true), U.isBot('Mozilla/5.0 (iPhone) Safari', false)],
  local: ['localhost', '127.0.0.1', '', 'suryaj13.github.io'].map(U.isLocal),
}));
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("usage")
    (d / "run.js").write_text(RUNNER)
    r = subprocess.run([NODE, str(d / "run.js"), str(WEB / "index.html")], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_a_visit_keeps_the_tag_and_the_referring_site_only(out):
    assert out["tagged"] == {"source": "reddit-onepiece", "medium": None, "campaign": None, "referrer": "reddit.com", "screen": "phone", "visit_no": 2}
    assert out["utm"]["source"] == "linkedin" and out["utm"]["medium"] == "post" and out["utm"]["screen"] == "desktop"
    assert out["self"]["referrer"] is None          # a reload of the site is not a referral


def test_a_row_holds_small_values_and_only_known_names(out):
    assert out["row"]["name"] == "card_view" and out["row"]["device"] == "d" and out["row"]["visit"] == "v"
    assert out["row"]["props"] == {"card": "OP-0001", "n": 1.23, "ok": True, "long": "x" * 80}
    assert out["unknown"] is None


def test_typing_is_a_search_and_picking_is_a_filter(out):
    assert out["typed"] == [["search", {"q": "luffy", "results": 12}]]
    assert out["one_letter"] == [] and out["same"] == [] and out["cleared"] == []
    [(name, props)] = out["picked"]
    assert name == "filter" and props["changed"] == "game,pump" and props["game"] == "onepiece" and props["looks"] == "pumped" and props["results"] == 7


def test_automated_and_local_copies_are_not_counted(out):
    assert out["bots"] == [True, True, False]
    assert out["local"] == [True, True, True, False]


def test_the_page_and_the_table_agree_on_event_names(out):
    sql = (Path(__file__).parent.parent / "supabase" / "schema.sql").read_text()
    allowed = re.search(r"name in \(([^)]*)\)\s*\n\s*and pg_column_size", sql).group(1)
    assert sorted(re.findall(r"'(\w+)'", allowed)) == sorted(out["events"])


def test_the_saved_site_is_the_same_page():
    docs = Path(__file__).parent.parent / "docs" / "index.html"
    assert docs.read_text() == HTML
