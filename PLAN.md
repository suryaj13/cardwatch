# cardquant plan

Where the project stands and what comes next. Updated 2027-01-01.

## Live today

- Real Magic, Pokémon and One Piece singles and sealed product (about 3,800 assets), with pictures and daily
  prices from TCGCSV, rebuilt every day by `.github/workflows/real-data.yml`.
- Screener with the pump score built in, movers, callouts, collection import and grading, track record.
- Sentiment collected daily from YouTube, three site feeds and Google Trends. Coverage is thin: the first run
  linked posts to 17 assets.

## Not there yet

- Grades rest on prices only. No individual sales, listings, buyers or sellers.
- Sentiment covers a sliver of the catalog.
- Tournament play, reprints and circulation are accepted by the model but nothing feeds them.
- Sports cards have no data source.
- The model is unproven on real outcomes.

## Sentiment and attention sources

Reddit is out: it stopped taking new requests for Data API access on October 31, 2026 and has said the remaining
public API ends in March 2027, so there is no access request left to file. The collector stays in the code, switched
off. The plan is to get the same signal from many smaller sources, so that no single one can be faked.

Rule for every source: only a feed or API the site offers, checked against its terms first. No page scraping.

### Step 1: no key needed

| Source | What it adds | Covers | Status |
|---|---|---|---|
| Better name matching | Links posts that say "Luffy alt art" instead of the full product name, and talk about a set to its boxes and packs. | all | done |
| More YouTube searches | Search by set name and by top cards, not just "market" phrases. Uses quota already available. | all | done (15 searches a day) |
| YouTube channels | Every upload of 22 channels that talk about prices and value, with what is said when captions can be read. `cardquant creators` backtests what each channel names against its game's market. | all; sports once prices exist | done, not yet run against the real API |
| Forum feeds (Discourse) | Collector discussion. Discourse forums publish `latest.rss` and `posts.rss`; Elite Fourum (Pokémon collecting) runs on Discourse. | Pokémon first | on hold: Elite Fourum asks agents not to systematically crawl it, so ask its admins first |
| Wikipedia pageviews | Daily attention per character or set (Charizard, Monkey D. Luffy). Official Wikimedia API, free, no key. | character level | done (top 80 characters) |
| More site feeds | Hobby news and finance blogs, podcasts. Each is one config line once the feed is confirmed. | all, sports included | find and confirm feeds |
| Google News search feeds | News mentions per card or set name. | all | confirm feed and terms |

### Step 2: free key or account (Surya creates, stored as GitHub secrets)

| Source | What it adds | Covers | Needs |
|---|---|---|---|
| Limitless TCG API | Tournament placings and decklists: which cards are actually played. | Pokémon, One Piece | access key, requested through a form in the account's API settings |
| TopDeck.gg API | Tournament standings and decklists. Free REST API; requires a visible credit and link. | Magic | API key, attribution on the site |
| Scryfall bulk data | Reprint history and format legality. Free daily files. | Magic | nothing (no key) |
| Bluesky search | Public posts mentioning a card. The docs describe it as open, but reports say search now returns 403 without an app password. | all | free account and app password |
| Twitch | Live viewers per game: game-level interest. Free with an app token. | game level | Twitch app (client ID and secret) |
| EDHREC | How many Commander decks run a card. Has open JSON endpoints but no published terms found. | Magic | ask EDHREC before using |

### Step 3: blocked or paid, revisit later

- Reddit Data API: closed to new requests since October 31, 2026. Nothing to file.
- Reddit Devvit app: possible, but only if the Devvit Rules allow sending data off the platform.
- X: paid API.
- Discord, TikTok, Facebook groups: no usable public API.

### How these reach the score

- Card-level mentions feed "real demand" and the pump score (one-source hype is a warning, many sources rising
  together is not).
- Character, set and game-level attention (Wikipedia, Twitch, Trends) become context for every card under them,
  so cards nobody names directly still get a signal.
- Tournament results and reprint history feed the case shown on each asset: played or not, reprint risk.

## Other work queued

- **Sales data:** find which marketplaces offer a legitimate sales feed and wire those in. No scraping.
- **Hosting:** Cloudflare Pages for the site and Render (free tier) for the live API. Waiting on accounts.
- **Sports cards:** catalog from Trading Card Database if its terms allow, otherwise ask them for access.
- **Collection tools:** search history; longer price history is limited by the source (starts February 2024).
- **Proof:** once a few months of real scores exist, check whether they predicted anything.
