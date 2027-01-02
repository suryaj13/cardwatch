# cardquant

**Live demo:** https://suryaj13.github.io/cardquant/ (real TCGplayer prices via TCGCSV, refreshed once a day)

Research tool for someone deciding which trading cards are worth holding. It covers One Piece, Magic,
Pokémon and sports cards with one pipeline and a profile per game. For every card it produces:

**Web app.** `cardquant serve --db market.db` opens it at http://127.0.0.1:8000: a screener, pushed prices,
what the model would buy, callouts, collection grading and the track record, with a detail panel per asset.
`cardquant export-ui out --db market.db` saves the same app with a frozen copy of the data, to host as static files. The live demo is that export, committed in `docs/` and served by GitHub Pages. The export needs no server for anything on it: it also grades a collection you give it, in the browser, without uploading the file.
`market.db` is not committed (`*.db` is ignored). The simulator is seeded, so this rebuilds the demo's database and export (on another machine a few component values can differ in their last digit, which is float arithmetic, not the data):

    cardquant demo --cards 160 --db market.db    # simulate and score
    cardquant iterate --db market.db             # backtest, tune, apply the weights, rescore
    cardquant backtest --db market.db            # backtest again on the tuned scores
    cardquant export-ui docs --db market.db      # rewrite docs/index.html and docs/snapshot.json

In the app: filter by game, asset type (singles, packs, boxes, all sealed), set, rarity, grade, score and price;
star assets into a watchlist kept in your browser; see the biggest 30-day movers; copy a link straight to one
asset; download the current list as CSV. Every asset links to the publisher's page and to a listing.
`cardquant demo --price-only` builds a made-up market with prices only, shaped like the real data below.

**Real cards.** This pulls real Magic, Pokémon and One Piece singles and sealed product from
[TCGCSV](https://tcgcsv.com), a free daily mirror of TCGplayer, then scores them and opens the app:

    pip install -e ".[data]"
    cardquant tcgcsv --data data/tcgcsv --db market.db     # names, sets, pictures, product pages, daily prices
    cardquant run --db market.db
    cardquant backtest --db market.db
    cardquant serve --db market.db

Each asset comes with its real name, set, rarity, TCGplayer product page and picture, and a market, lowest and
typical listing price per day (history from TCGCSV's price archive, which starts 2024-02-08). The first run
downloads about 120 past days once; later runs add one day.
That source has prices only. It publishes no individual sales, listings, buyers or sellers, so on real data the
hard-to-move sub-score and the buyer checks are left empty, and grades rest on how steady the price is and how
often it moves. The importer follows TCGCSV's usage guidelines: one sync a day, a named User-Agent, a pause
between requests, and each day's archive downloaded once and never again. Sports cards are not on TCGplayer.

**Singles and sealed product.** Packs, boxes and cases are scored as assets next to singles (`product_type` in
`cards.csv`). With a `set_contents.csv` of pull rates, each sealed product also gets a rip value (what its
contents average when opened), a sealed premium, and a `below_rip_value` setup.

1. **A clean price** that a handful of sales can't move, shown next to the naive price most sites display.
2. **A score out of 100 and a grade**, made of four parts you can inspect: hard to move, real demand,
   easy to sell, steady price. 33 components sit underneath, each returned with its raw number.
3. **A case**: reasons for and risks against, each tied to a number: tournament play, online chatter and
   its tone, supply in circulation, reprint, ban and rotation risk, store buylists, ease of selling.
4. **Spike labels**: manufactured, organic or unclear, each with its evidence.
5. **Alerts** for suspicious individual sales, even when they didn't move the price.
6. **A track record**: what prices did after every label, and whether past scores predicted anything.
7. **A screener** to shortlist cards by score, price, play, risk and liquidity.
9. **A pump score** for how pushed a price looks, **setups** the model would buy on, and a **trade log** of
   every position it would have taken, graded after costs.
10. **A tuning loop** that refits the weights and keeps only changes that hold up on held-back dates.
8. **Collection grading**: import a collection exported from Collectr or another app and get a portfolio
   grade, exposures, strengths, risks and the holdings dragging the grade down.

It organises evidence. It does not tell anyone what to buy, and nothing here is financial advice.

## Quick start

    pip install -e ".[dev]"
    cardquant demo                    # simulate a market, run everything, print results
    cardquant serve --db market.db    # JSON API at http://127.0.0.1:8000  (docs at /docs)
    pytest

## Status: what is real and what is not

- The engine, API and tests are complete and run end to end.
- **All numbers so far come from a simulated market** (`cardquant/simulate.py`). The simulator and the
  detector share assumptions, so its precision and recall validate the plumbing, not the real world.
- No live collectors are included. Real data enters through CSVs (below). Check each marketplace's
  terms before collecting from it.
- Scoring weights are hand-set starting points in `score.py` and `spikes.py`, to be tuned on real outcomes.
- A fake sale that doesn't move the displayed price is not a spike, but it is held out of the clean price and raised as an alert.
- In the simulation the score ranks cards by how far the displayed price strays from the clean price, but it
  does not predict which card gets a spike next. The simulator gives each card at most one event, so that test
  only becomes meaningful on real data.

## Using real data

Put CSVs in a folder and run `cardquant ingest DIR --db market.db && cardquant run --db market.db`.

| File | Required columns | Optional columns |
|---|---|---|
| `cards.csv` | card_id, name | game, set_code, rarity, subject, variant, reprintable, print_run, rookie |
| `listings.csv` | card_id, date, seller_id, price (one row per live listing per daily snapshot) | venue, qty, seller_age_days |
| `sales.csv` | card_id, date, price | venue, qty, buyer_id, seller_id, status (settled or cancelled) |
| `buylist.csv` (optional) | card_id, date, price | |
| `sentiment.csv` (optional) | card_id, date, mentions, unique_authors | tone (-1 to +1) |
| `population.csv` (optional) | card_id, date, graded_total | |
| `play.csv` (optional) | card_id, date, deck_share | |
| `calendar.csv` (optional) | card_id, date, kind (reprint, ban, rotation, catalyst), probability, note | |

Missing optional data is skipped, never scored as zero. Without `buyer_id`, buyer-concentration checks go blind.
Daily listing snapshots can't be backfilled, so start collecting them first.

## Games

One pipeline, with a profile per game in `games.py` that changes what matters:

| Game | What the profile changes |
|---|---|
| One Piece | Baseline weights. Reprint, ban and rotation are the event risks. |
| Magic | Tournament play and store buylists weigh more; graded supply weighs less. Reprints hit hardest. Cards marked `reprintable = 0` (Reserved List) carry no reprint risk. |
| Pokémon | Play weighs little; graded supply and breadth and tone of chatter weigh more. Wider mid-price band. |
| Sports | No tournament play: the use index is player performance. Event risks are injury, suspension, retirement and new releases. Unpaid auction sales and repeated buyer-seller pairs weigh more. Thresholds expect far fewer sales per card. |

Optional card columns any game can use: `subject` (character or player), `variant` (printing or grade; each
variant is its own card row), `reprintable`, `print_run` (serial-numbered copies), `rookie`.
Percentiles are ranked within a game. Any game name not recognised uses the baseline profile.

Filters on `/cards`, `/screen`, `/callouts` and `/rankings`: `game`, `set_code`, `rarity`, `subject`,
`variant`, `rookie`, `serial`, plus `max_print_run` on the screener. `GET /games` and `GET /filters?game=`
list what is available. The profile weights are starting judgments, not fitted values: tune them with the backtest.

## Pump score, setups and positions

The model works in three layers, and a card must pass each before the next is asked (`signals.py`):

1. **Pump score, 0 to 100.** Is the price being pushed? 60+ is pumped, 35 to 59 frothy, under 35 clean. It adds
   up manufactured-looking spikes, a displayed price above what independent sales support, suspicious sales,
   the same accounts trading back and forth, new or concentrated sellers, and a run-up with nothing behind it.
   A card repricing on real demand is not penalised for the lag in its clean price.
2. **Quality.** The 33-component score and the case for and against.
3. **Setups.** Five reasons demand may be about to outrun supply while the price hasn't moved: play before
   price, supply drain, stores lead, confirmed breakout, fixed supply with a growing audience. A setup becomes a
   "would buy" only if the card is not frothy or pumped, shows real trading activity, has no near-term event
   risk, and scores 55 or more on quality.

    cardquant pump --db market.db          # what looks pushed, and why
    cardquant positions --db market.db     # what the model would buy today, and why

**Cards are valued as assets at their clean price.** No marketplace is assumed: people buy and sell in
person, at shows, between collectors and through vendors, so a position's return is the change in what
the card is worth. Two optional knobs model how you transact: `--buy-at 0.8` for a dealer-style buy at 80%
of fair value, and `--cost 0.15` for what a marketplace would take on a sale. Both default to off.

**Every setup is tested before it is trusted** (`trades.py`). The backtest opens a position whenever a setup
fires and closes it on a 20% stop, when the pump score reaches 60, or after 45 days. Each setup is graded on
its closed positions: *working* (10+ positions, gained in both the earlier and later half, and beat the
baseline), *not working*, or *unproven*. Setups graded not working stop producing signals. The baseline is
what holding any filter-passing card returned, since a rising market lifts everything.
`GET /trades` lists every simulated position.

## Sentiment from several sources

    pip install -e ".[sentiment]"
    cp sentiment.example.toml sentiment.toml      # then edit
    cardquant sentiment --db market.db --config sentiment.toml --since 2026-10-01
    cardquant run --db market.db

`sentiment.py` pulls chatter from every source you configure, links each post to cards by name, scores its
tone, and writes daily tables the score already reads.

| Source | Needs | Notes |
|---|---|---|
| `rss` | nothing | Any public RSS or Atom feed: forums, blogs, news. |
| `youtube` | `YOUTUBE_API_KEY` | Keyword searches, plus every upload of the channels listed under `channels`: titles, descriptions, view counts, and what is said when captions can be read. |
| `reddit` | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | Off. See "Reddit" below. |
| `trends` | nothing | Google Trends search interest through pytrends: unofficial, slow, breaks sometimes. |
| `csv` | a file | Posts you gathered yourself, from anywhere. |

- A source that fails or lacks credentials is skipped and reported; the others still run.
- Only feeds and APIs a site offers are used. There is no page scraper. Check each site's terms.
- **Linking:** a post counts for a card when the card's name appears in it. A name shared by several printings
  counts for all of them unless the post names the set or variant. Names of three letters or fewer are skipped.
- **Tone:** a hobby-specific word list by default, because general sentiment models misread card slang
  ("sick", "broken", "fire"). `--scorer transformer` uses an open model instead; label a few hundred posts
  yourself and compare before trusting either.
- **Privacy:** post text is not stored. Authors are stored as hashes, with the post's link for auditing.
- **Why several sources:** one account or one subreddit is easy to fake. The score records how many sources
  are active and how many are rising; hype on one source only, and posts calling a card a buyout or pump,
  both raise the pump score.
- The live fetchers were written without network access and are untested against the real services.

### Reddit

Reddit is not a source today and is unlikely to become one. Reddit closed self-service API keys in November 2025,
stopped taking new requests for API access on October 31, 2026, and has said the remaining public API ends in
March 2027. Logged-out `.json` pages were shut off in May 2026. This project was never approved, so there is no
allowed way for it to read subreddits, and it does not scrape them. The `reddit` source stays in the code for
anyone who already holds approved credentials. What stands in for it: the site feeds under `[rss]`, Wikipedia
page views, Google Trends, and the YouTube channels below, which is where most card-market talk with a date and a name attached
happens anyway.

## Creator picks: do the channels call it early?

    cardquant sentiment --db market.db --config sentiment.toml --since 2026-12-01
    cardquant creators --db market.db

`sentiment.toml` lists YouTube channels picked for talking about prices, value and sealed product in each game.
Every upload of each channel is read, back 120 days on the first run. For every channel and every asset it has
named, the first video that names the asset is one call. `creators.py` then measures each call:

- **Forward return** at 7, 30 and 60 days from the clean price on the day of the video.
- **Against its market:** minus the average asset of the same game over the same days, so a rising market does
  not flatter anyone. Card returns are lopsided (most assets barely move, a few run), so the average is used,
  not the median, and the most extreme 1% of moves are capped for the market and the call alike. A channel
  naming assets at random scores zero; a test checks that.
- **Per channel:** number of calls, how often they beat the middle asset, median and mean excess, and a t-stat. A
  verdict needs 10 finished calls and a mean excess of at least 2%; before that the row says "too few calls".
- **Given back:** a rise at 7 days that is gone by 60 is marked, because that is what a pump looks like.
- **Named for the first time lately:** assets first named in the last 21 days, who named them, what the price
  has done since, and the asset's own score and pump label. An asset that is already up 25% or already reads
  as pumped says so on its row.

The page shows this under "Creator picks" and `GET /creators` serves it.

What it cannot say: it sees that a card was named, not whether the creator said buy or avoid (only the tone of
the words). A channel that warns about pumps will show as lagging and be right. Card names are matched in text,
so auto-captions that mishear a name miss it, and a name shared by several printings counts for all of them
unless the video names the set. YouTube often refuses caption requests from cloud servers; when it does, titles
and descriptions are still read. The channel list was chosen from public roundups, not from this backtest:
`cardquant creators` is how a channel earns or loses its place. The live fetchers have not been run against
YouTube from a machine with network access.

## Improving the model

    cardquant tune --db market.db --apply      # refit weights, keep only what holds up
    cardquant iterate --db market.db           # run, backtest, tune, apply, rescore, re-test, log

`tune.py` learns per-game component weights on the first 60% of backtest dates and judges them on the last
40%, which it never saw. New weights are kept only if they beat the hand-set ones on those held-back dates.
No component can fall below a quarter of its hand-set weight or rise above 45% of its sub-score. `iterate`
runs the whole loop once and appends the result to a log (`GET /tuning`). Once weights are accepted the
held-back dates are used up, so run `iterate` again as new data arrives, not repeatedly on the same data.
Schedule it (cron, a GitHub Action) after each data refresh to keep the model improving.

## Backtest

    cardquant backtest --db market.db            # after `cardquant run`
    cardquant ingest-prices prices.csv --db hist.db && cardquant run --db hist.db && cardquant backtest --db hist.db

On each rebalance date every card is scored using only data up to that date. The next 30 days are then
measured: return, worst drawdown, how far the displayed price strayed from the clean price, and whether a
spike followed. The report gives:

- **Rank correlation (IC)** of the overall score and each sub-score against each outcome, with a t-stat.
- **Score bands**: average outcome for the lowest fifth of scores up to the highest.
- **A basket**: holding the top band against holding every card, valued at the clean price (an optional
  `--cost` models what you give up on each sale).
- **Per game** and **per grade** breakdowns.
- **All 33 components tested alone**, marked as pulling their weight, no clear signal, or wrong way.
  This is the table to tune weights from.

`GET /backtest` serves the stored result and `GET /cards/{id}/backtest` shows one card's past scores next to
what its price did afterwards.

**Backtesting on real history today.** `ingest-prices` takes a plain table of `card_id, date, price` (plus
optional name, game, set_code). Price history like this exists publicly; listing history does not. In this
mode the steadiness and price-based parts work and the supply and manipulation parts are skipped and say so.
`--mtgjson` reads MTGJSON's AllPrices file; that reader has not been tested against the live file.

Read the result as a risk model: the score is built to rank cards by fragility, not to predict which go up.

## Callouts

    cardquant callouts --db market.db --md callouts.md                 # every game, each in its own mid-price band
    cardquant callouts --db market.db --game pokemon --min-price 20 --max-price 300

Scans every card displayed in the price band and calls out three kinds: **fishy** (signs the displayed price
was pushed), **speculative** (price ran up while evidence of demand is weak) and **thin** (little money would
move it). Each callout lists its evidence and what would clear it, and the Markdown report is ready to share.
Callouts never include seller or buyer ids, and a pattern is not proof of intent: say "looks like", not "is".
Reports built from the simulator are stamped as sample output.

## Grading a collection

    cardquant sample-collection mine.csv --db market.db    # example file to try
    cardquant portfolio mine.csv --db market.db

Or through the API: `POST /portfolios` with the CSV as the request body returns an id and the graded report;
`GET /portfolios/{id}` re-grades it against today's scores; `PUT` replaces it with a fresh export; `DELETE` removes it.

- **Connecting Collectr means uploading its export.** No public Collectr API was found, and the tool never
  asks for anyone's Collectr login. Column names are matched by alias (Product Name, Set, Quantity,
  Average Cost Paid, Grade and common variants), so exports from other apps and plain spreadsheets work too.
  Collectr's exact export columns were not verified; add any missing header to `ALIASES` in `portfolio.py`.
- **In the saved page it runs in the browser.** An export (`cardquant export-ui`, the live demo) has no server, so
  `web/index.html` carries a JavaScript port of `portfolio.py` that grades against the scores in `snapshot.json`.
  The file never leaves the browser; it is kept in local storage until removed. `tests/test_web_grade.py` runs
  both versions on the same collections and fails if the reports differ, so change them together. The demo's
  market is simulated, so a real collection finds no matches there: export from a database of real data to use it.
- **Matching is by card id, then by name and set.** Rows that don't match are returned with a reason.
  Real use needs a shared id (such as the TCGplayer product id) in both the catalogue and the export.
- **Portfolio grade** = 75% value-weighted card score + 15% diversification + 10% exit liquidity
  (how long the market would take to absorb your copies at its recent sales pace).
- **Cards are priced as ungraded copies.** Condition and grade are carried through but not priced.
- **The collection id is the only key.** There are no user accounts yet; add them before hosting this publicly.

## How each number is made

**Clean price** (`pricing.py`): cancelled sales never count; one buyer's same-day purchases count once; a sale
more than 40% from the current clean price is held out until 5+ such sales from 4+ buyers land within 7 days;
the price is the 14-day median of what's left. Confidence is n / (n + 8).

**Cost to move** (`book.py`): sum of price x quantity over listings below 1.5x the lowest ask.

**Spikes** (`spikes.py`): a spike is the naive price or lowest ask reaching 1.5x the 30-day median clean price.
Evidence comes only from the 7 days before. Manufactured evidence: one buyer took most copies, listings
vanished without sales, cancelled orders, one seller's share jumped, new-account sellers, a price set by one or
two sales, chatter from repeat accounts, a flat store buylist. Organic evidence: many buyers at the higher
price, broad chatter, rising tournament play, a calendar catalyst, a rising buylist, a confirmed clean price.

**Score** (`score.py`): hard to move 30%, real demand 25%, steady price 25%, easy to sell 20%, scaled down by
upcoming reprint, ban or rotation risk. `GET /methodology` lists all 33 components with weights and a
one-line description each. Scores can be computed as of any past day using only data up to that day.

**Case** (`score.py`): plain-sentence reasons for and against, generated from the same metrics.

**Score check** (`validate.py`): scores every card on several past dates, then reports what the next 30 days
looked like for each score band. A useful score shows smaller swings and fewer spikes as it rises.

**Scorecard** (`scorecard.py`): giveback = share of the spike gone 30 days later, measured on the clean price.

## Who is using it

The hosted page counts visits and what people do, so it is possible to see how many people use the site, how many
come back, and which link sent them. Rows go to one insert-only table in Supabase (`supabase/schema.sql`): the page
can add rows and cannot read, change or delete them.

| Event | Sent when | Holds |
|---|---|---|
| `visit` | the page loads | the `?src=` tag (or `utm_source`), the referring site's host, phone/tablet/desktop |
| `view` | a section is opened | which section |
| `search` | a name is typed in the screener | the text, how many results |
| `filter` | a screener filter is picked | which filters, how many results |
| `card_view` | an asset is opened | its id, game, type, grade |
| `collection_import` | a collection is graded | how many holdings matched and the grade, never the contents or costs |
| `outbound_click` | a link to the official page or a listing is followed | the asset, the site |
| `watch`, `export` | a watchlist star, a CSV download | the asset, the row count |

Every row carries a random id for the browser and one for the page load. No names, emails or full addresses.
Nothing is sent from a local copy (`localhost`, a file), from automated browsers, or after someone presses
"Turn off" in the corner of the page.

Tag each link you post so the source shows up: `https://suryaj13.github.io/cardquant/?src=reddit-onepiece`.

Read the numbers in the Supabase SQL editor:

```sql
select * from card_totals;        -- visitors, users (did at least one thing), returning, graded a collection
select * from card_daily;         -- the same per day, with new visitors
select * from card_sources;       -- per ?src= tag or referring site
select * from card_top_assets;    -- what gets opened
select * from card_top_searches;  -- what gets typed
```

A browser id counts devices, not people: someone on a phone and a laptop is two. To try it on a local copy, run
`localStorage.setItem("cardquant.usage", "dev")` in the console and reload; those rows are marked `dev` and left
out of every view. To point it at another project, run `supabase/schema.sql` there and change `USAGE_DB` in
`cardquant/web/index.html`. Blank values send nothing.

## API

    GET /cards?q=&sort=overall&order=desc&limit=50&offset=0
    GET /cards/{card_id}              score, sub-scores, components, flags, spikes
    GET /cards/{card_id}/history      daily clean vs naive price, listings, cost to move
    GET /cards/{card_id}/holdouts     sales left out of the clean price, with reasons
    GET /cards/{card_id}/score-history   weekly score and sub-scores
    GET /screen?min_overall=70&min_deck_share=0.05&max_event_risk=0.1&no_manufactured_spikes=true
    GET /spikes?label=manufactured
    GET /alerts
    GET /rankings/easiest-to-move
    GET /scorecard                    track record and score check
    GET /methodology                  weights, descriptions, grade bands

## Layout

    cardquant/simulate.py   synthetic market with ground truth
    cardquant/ingest.py     CSV loader for real data
    cardquant/pricing.py    clean and naive price, held-out sales
    cardquant/book.py       daily supply signals and cost to move
    cardquant/spikes.py     spike detection and labelling
    cardquant/score.py      the four-part score, grade, case and flags
    cardquant/scorecard.py  30-day outcomes and summary
    cardquant/validate.py   score check on past dates, suspicious-sale alerts
    cardquant/portfolio.py  collection import, matching and portfolio grade
    cardquant/callouts.py   scan for fishy, speculative and thin cards; shareable report
    cardquant/games.py      per-game profiles: weights, event risks, thresholds, wording
    cardquant/backtest.py   walk-forward backtest, IC, score bands, basket, component tests
    cardquant/sentiment.py  multi-source chatter: fetch, link to cards, tone, aggregate
    cardquant/signals.py    pump score, setups, filters, would-buy list
    cardquant/trades.py     simulated positions and the grading of each setup
    cardquant/tune.py       weight tuning with held-back validation
    cardquant/pipeline.py   runs all of the above
    cardquant/api.py        FastAPI read API
    cardquant/cli.py        command line
    tests/                  57 tests (test_web_grade.py needs node)
