"""Market sentiment from several independent sources, turned into the tables the score reads.

Sources (each is optional; a source that fails or lacks credentials is skipped and reported):
  reddit    Reddit's official Data API through PRAW. Needs approved credentials; this never
            scrapes Reddit pages or uses unauthenticated endpoints.
  youtube   YouTube Data API v3 (free key): keyword searches, and every upload of the channels you follow
            (titles, descriptions, view counts, and what is said when captions can be read).
  rss       Any public RSS/Atom feed: forums, blogs, news sites that publish one.
  trends    Google Trends search interest through pytrends (unofficial, rate-limited, can break).
  csv       A file of posts you gathered yourself: source,date,author,text[,game,url,engagement].
Check each site's terms before pointing a collector at it. Only feeds and APIs a site offers
are used here; there is no page scraper.

Pipeline: fetch posts -> link each post to cards by name -> score tone -> aggregate per card
per day, overall and per source. What is stored is counts and tone, a hashed author id and the
post's link. Post text is not kept.

Why several sources: one loud account or one subreddit is easy to fake. Chatter that rises on
several unrelated sources at once is much harder to manufacture, so the score records how many
sources are active and how many are rising, and the pump score treats one-source hype as a warning.
"""
import hashlib
import os
import re
import numpy as np
import pandas as pd
from .games import game_key
from .score import normalize_cards

POST_COLS = ["source", "post_id", "date", "author", "text", "game", "url", "engagement"]
MAX_SHARED = 6            # a name matching more cards than this is too ambiguous to use
MAX_SHARED_SHORT = 12     # the same limit for a short name (the part before the brackets), after narrowing by set and version
# How people write a version, and the words the catalog uses for it.
VARIANT_WORDS = {"alt art": "alternate art", "alt arts": "alternate art", "aa": "alternate art", "alternate art": "alternate art",
                 "full art": "full art", "fa": "full art", "sp": "sp", "manga": "manga", "manga art": "manga", "parallel": "parallel",
                 "borderless": "borderless", "showcase": "showcase", "extended art": "extended art", "serialized": "serialized",
                 "sir": "special illustration rare", "special illustration rare": "special illustration rare",
                 "ir": "illustration rare", "illustration rare": "illustration rare", "secret rare": "secret", "secret": "secret",
                 "gold": "gold", "rainbow": "rainbow", "treasure rare": "treasure rare", "tr": "treasure rare", "foil": "foil"}
# Words that end a sealed product's name; what is left is the set's name.
SEALED_TAIL = re.compile(r"\s*[-:]?\s*(collector |play |set |draft |bundle |gift )?(booster|boosters|booster box|booster pack|booster display|"
                         r"booster bundle|booster box case|booster case|display|display case|elite trainer box|elite trainer box case|"
                         r"bundle|case|box|pack)( case)?$")


def short_name(name):
    """'Monkey.D.Luffy (119) (Alternate Art)' -> 'monkey d luffy': what people actually type."""
    return _norm(re.sub(r"\s*[\(\[].*$", "", str(name or "")).split(" - ")[0])


def _safe_short(name):
    toks = name.split()
    return len(toks) >= 2 or (len(toks) == 1 and len(toks[0]) >= 7)

# Hobby-specific tone words. Generic sentiment models misread card slang ("sick", "broken", "fire").
POSITIVE = ["love", "amazing", "great", "underrated", "undervalued", "must have", "staple", "strong", "broken", "busted",
            "meta", "winning", "won", "top cut", "grail", "gorgeous", "beautiful", "fire", "sick", "insane", "bullish",
            "pick up", "picking up", "chase", "favorite", "best", "goated", "heat", "iconic", "clean", "worth it"]
NEGATIVE = ["overpriced", "overrated", "overhyped", "scam", "fake", "dump", "dumping", "crash", "crashing", "tanking",
            "bubble", "avoid", "dead", "unplayable", "power crept", "dropping", "bad", "trash", "mid", "regret",
            "banned", "ban incoming", "reprinted", "getting reprinted", "not worth", "bearish", "sell now", "falling"]
MANIPULATION = ["buyout", "bought out", "buy out", "manipulated", "manipulation", "price fixing", "shill", "shilling",
                "pump", "pumped", "pump and dump", "artificial", "fake sales", "fake sale", "market manipulation"]
NEGATORS = {"not", "no", "never", "isnt", "isn't", "wasnt", "wasn't", "dont", "don't", "aint", "ain't", "hardly"}


def _norm(s):
    return re.sub(r"[^a-z0-9']+", " ", str(s).lower().replace("é", "e")).strip()


def _phrases(words):
    return sorted({_norm(w) for w in words}, key=len, reverse=True)


_POS, _NEG, _MAN = _phrases(POSITIVE), _phrases(NEGATIVE), _phrases(MANIPULATION)


def tone_of(text):
    """Return (tone in -1..1, True if the post talks about manipulation). Lexicon based, with simple negation."""
    t = " " + _norm(text) + " "
    pos = neg = 0
    for words, sign in ((_POS, 1), (_NEG, -1)):
        for w in words:
            for m in re.finditer(r"(?<= )" + re.escape(w) + r"(?= )", t):
                before = t[:m.start()].split()[-2:]
                flip = any(b in NEGATORS for b in before)
                if (sign > 0) != flip:
                    pos += 1
                else:
                    neg += 1
    manip = any(re.search(r"(?<= )" + re.escape(w) + r"(?= )", t) for w in _MAN)
    return (0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)), manip


def make_scorer(kind="lexicon"):
    """'lexicon' (default, no dependencies) or 'transformer' (needs `transformers`; a general social-media
    model, so check it against posts you label yourself before trusting it on card slang)."""
    if kind == "lexicon":
        return tone_of
    if kind == "transformer":
        from transformers import pipeline
        clf = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", top_k=None)

        def score(text):
            probs = {d["label"].lower(): d["score"] for d in clf(str(text)[:1000])[0]}
            return probs.get("positive", 0) - probs.get("negative", 0), tone_of(text)[1]
        return score
    raise ValueError(f"unknown scorer {kind!r}")


# ---------------------------------------------------------------- linking posts to cards
class CardIndex:
    """Finds card names inside free text. A name shared by several printings counts for all of them."""

    def __init__(self, cards):
        c = normalize_cards(cards)
        self.by_first, self.short = {}, {}
        for r in c.itertuples():
            name = _norm(r.name)
            toks = name.split()
            if not toks or (len(toks) == 1 and len(toks[0]) <= 3):
                continue                       # too short to match safely
            extra = _norm(" ".join(re.findall(r"[\(\[]([^\)\]]*)[\)\]]", str(r.name))))      # what the brackets say
            cand = (r.card_id, r.game_key, _norm(r.set_code), _norm(r.variant), extra)
            self.by_first.setdefault(toks[0], {}).setdefault(name, []).append(cand)
            # Also under the short name people type. Sealed product: under its set's name, so talk about a set
            # reaches its boxes and packs.
            sealed = getattr(r, "product_type", "single") != "single"
            short = SEALED_TAIL.sub("", name).strip() if sealed else short_name(r.name)
            if short and short != name and (len(short.split()) >= 2 if sealed else _safe_short(short)):
                self.short.setdefault(short.split()[0], {}).setdefault(short, []).append(cand)

    def find(self, text, game=None):
        t = _norm(text)
        toks = t.split()
        padded = f" {t} "
        gk = game_key(game) if game else None
        out = {}
        for i, tok in enumerate(toks):
            for name, cands in self.by_first.get(tok, {}).items():
                n = len(name.split())
                if " ".join(toks[i:i + n]) != name:
                    continue
                c = [x for x in cands if not gk or gk == "default" or x[1] == gk] or ([] if gk and gk != "default" else cands)
                by_set = [x for x in c if x[2] and f" {x[2]} " in padded]
                c = by_set or c
                by_var = [x for x in c if x[3] and x[3] != "raw" and f" {x[3]} " in padded]
                c = by_var or c
                if 0 < len(c) <= MAX_SHARED:
                    for x in c:
                        out[x[0]] = len(c) > 1
        said = {full for words, full in VARIANT_WORDS.items() if f" {words} " in padded}
        for i, tok in enumerate(toks):                       # short names: only where the full name found nothing
            for name, cands in self.short.get(tok, {}).items():
                n = len(name.split())
                if " ".join(toks[i:i + n]) != name:
                    continue
                c = [x for x in cands if not gk or gk == "default" or x[1] == gk] or ([] if gk and gk != "default" else cands)
                c = [x for x in c if x[2] and f" {x[2]} " in padded] or c
                if said:                                     # "alt art", "SP": keep the printings whose brackets say so
                    c = [x for x in c if any(v in f" {x[4]} " or v in f" {x[3]} " for v in said)] or c
                if 0 < len(c) <= MAX_SHARED_SHORT:
                    for x in c:
                        out.setdefault(x[0], True if len(c) > 1 else False)
        return out                              # {card_id: shared_with_other_printings}


def link_posts(posts, cards, scorer=tone_of):
    """posts: DataFrame with POST_COLS. Returns one row per (post, card) with tone, hashed author, no text."""
    idx = CardIndex(cards)
    rows = []
    for p in posts.itertuples():
        game = getattr(p, "game", None)
        hits = idx.find(p.text, game if isinstance(game, str) and game else None)      # no game: any game can match
        if not hits:
            continue
        tone, manip = scorer(p.text)
        author = hashlib.sha256(f"{p.source}:{p.author}".encode()).hexdigest()[:16] if p.author else None
        for cid, shared in hits.items():
            rows.append((p.source, str(p.post_id), str(p.date)[:10], author, cid, round(float(tone), 3), bool(manip),
                         float(getattr(p, "engagement", 0) or 0), getattr(p, "url", None), shared))
    return pd.DataFrame(rows, columns=["source", "post_id", "date", "author", "card_id", "tone", "manipulation_talk",
                                       "engagement", "url", "shared_name"])


def aggregate(linked):
    """Return (sentiment, sentiment_sources). One author counts once per card per day per source."""
    cols = ["card_id", "date", "mentions", "unique_authors", "tone", "manip_mentions"]
    if linked.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=["card_id", "date", "source", "mentions", "unique_authors", "tone"])
    l = linked.drop_duplicates(["source", "post_id", "card_id"]).copy()
    l["who"] = l["author"].fillna(l["source"] + ":" + l["post_id"])
    per = l.groupby(["card_id", "date", "source"]).agg(mentions=("post_id", "size"), unique_authors=("who", "nunique"),
                                                       tone=("tone", "mean"), manip=("manipulation_talk", "sum")).reset_index()
    tot = per.assign(tw=per["tone"] * per["mentions"]).groupby(["card_id", "date"]).agg(
        mentions=("mentions", "sum"), unique_authors=("unique_authors", "sum"), tw=("tw", "sum"), manip_mentions=("manip", "sum")).reset_index()
    tot["tone"] = (tot["tw"] / tot["mentions"]).round(3)
    return tot[cols], per.drop(columns="manip").round({"tone": 3})


# ---------------------------------------------------------------- sources
class CSVSource:
    name = "csv"

    def __init__(self, path, **_):
        self.path = path

    def fetch(self, since):
        df = pd.read_csv(self.path)
        for col in POST_COLS:
            if col not in df.columns:
                df[col] = None
        df["post_id"] = df["post_id"].fillna(pd.Series(df.index.astype(str), index=df.index))
        return df[pd.to_datetime(df["date"]) >= pd.Timestamp(since)][POST_COLS]


class RSSSource:
    """Public RSS/Atom feeds. feeds: [{"url": ..., "game": ..., "name": ...}]."""
    name = "rss"

    def __init__(self, feeds, **_):
        self.feeds = feeds

    def fetch(self, since):
        import feedparser
        rows = []
        for f in self.feeds:
            d = feedparser.parse(f["url"])
            for e in d.entries:
                when = e.get("published_parsed") or e.get("updated_parsed")
                if not when:
                    continue
                date = pd.Timestamp(*when[:6])
                if date < pd.Timestamp(since):
                    continue
                rows.append((f.get("name", "rss"), e.get("id") or e.get("link"), date.strftime("%Y-%m-%d"), e.get("author"),
                             f"{e.get('title', '')} {re.sub('<[^>]+>', ' ', e.get('summary', ''))}", f.get("game"), e.get("link"), 0))
        return pd.DataFrame(rows, columns=POST_COLS)


class RedditSource:
    """Official Reddit Data API via PRAW. Needs approved credentials in the environment."""
    name = "reddit"

    def __init__(self, subreddits, limit=200, comments=20, client_id_env="REDDIT_CLIENT_ID",
                 client_secret_env="REDDIT_CLIENT_SECRET", user_agent="cardquant research (non-commercial)", **_):
        self.subreddits, self.limit, self.comments = subreddits, limit, comments
        self.id_env, self.secret_env, self.agent = client_id_env, client_secret_env, user_agent

    def fetch(self, since):
        cid, secret = os.environ.get(self.id_env), os.environ.get(self.secret_env)
        if not cid or not secret:
            raise RuntimeError(f"set {self.id_env} and {self.secret_env}; Reddit requires approved API credentials")
        import praw
        r = praw.Reddit(client_id=cid, client_secret=secret, user_agent=self.agent)
        cut = pd.Timestamp(since).timestamp()
        rows = []
        for s in self.subreddits:                                   # [{"name": "OnePieceTCG", "game": "one_piece"}]
            for post in r.subreddit(s["name"]).new(limit=self.limit):
                if post.created_utc < cut:
                    continue
                day = pd.Timestamp(post.created_utc, unit="s").strftime("%Y-%m-%d")
                rows.append(("reddit", post.id, day, str(post.author), f"{post.title} {post.selftext}", s.get("game"),
                             f"https://reddit.com{post.permalink}", post.score))
                if self.comments:
                    post.comments.replace_more(limit=0)
                    for c in post.comments[:self.comments]:
                        rows.append(("reddit", c.id, pd.Timestamp(c.created_utc, unit="s").strftime("%Y-%m-%d"), str(c.author),
                                     c.body, s.get("game"), f"https://reddit.com{c.permalink}", c.score))
        return pd.DataFrame(rows, columns=POST_COLS)


def channel_key(channel_id):
    """How a YouTube channel appears in the stored posts: authors are kept as hashes, never as names."""
    return hashlib.sha256(f"youtube:{channel_id}".encode()).hexdigest()[:16]


def _transcript(video_id, limit=20000):
    """The spoken words of a video, when YouTube serves captions for it. Needs `youtube-transcript-api`.
    YouTube often refuses these requests from cloud servers, so a miss is normal and returns ''."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi as Api
        try:
            parts = [getattr(x, "text", None) or x.get("text", "") for x in Api().fetch(video_id)]       # 1.x
        except (AttributeError, TypeError):
            parts = [x["text"] for x in Api.get_transcript(video_id)]                                     # older releases
        return " ".join(parts)[:limit]
    except Exception:
        return ""


def same_channel(wanted, title):
    """Is the channel a name search returned the one that was asked for? 'CollectPokemon' is 'Collect Pokemon' and
    'SlabStox' is 'SlabStox Sports Cards', but 'MTG Fast Finance' is not 'Caleb Hammer'."""
    a, b = _norm(wanted), _norm(title)
    if not a or not b:
        return False
    if a.replace(" ", "") in b.replace(" ", "") or b.replace(" ", "") in a.replace(" ", ""):
        return True
    ta, tb = set(a.split()), set(b.split())
    return len(ta & tb) / len(ta) >= 0.6


class YouTubeSource:
    """YouTube Data API v3 (free key), two ways in:

    queries   [{"q": "one piece tcg market", "game": "one_piece"}]: a keyword search. 100 quota units each.
    channels  [{"name": "Alpha Investments", "handle": "@AlphaInvestments", "game": ""}]: every upload of a channel
              you trust, back `channel_days` days. About 2 units a channel a day. Give "id" (UC...) or "handle" when you
              know it; with only a name the channel is looked up once (100 units) and remembered in `cache`.
              A blank game means the channel covers several games, so a card of any game can match.
    transcripts = true also reads what is said in each new video (see _transcript); off by default.
    After fetch(), .details lists the channels that were followed, for the creator track record (creators.py), and
    .retired holds the keys of channels that were followed before and are not any more (removed from the list, or
    found to be the wrong channel), so their stored posts can be dropped."""
    name = "youtube"
    API = "https://www.googleapis.com/youtube/v3"

    def __init__(self, queries=None, channels=None, max_results=25, key_env="YOUTUBE_API_KEY", channel_days=120,
                 max_videos=150, transcripts=False, max_transcripts=40, cache="data/sentiment/channels.json",
                 get=None, transcript=None, **_):
        self.queries, self.channels, self.max_results, self.key_env = queries or [], channels or [], max_results, key_env
        self.channel_days, self.max_videos, self.transcripts, self.max_transcripts = channel_days, max_videos, transcripts, max_transcripts
        self.cache, self._get, self._transcript, self.details, self.retired = cache, get, transcript or _transcript, None, []

    def _call(self, path, **params):
        if self._get:                                                # tests pass a stand-in
            return self._get(path, params)
        import requests
        r = requests.get(f"{self.API}/{path}", timeout=30, params={**params, "key": os.environ[self.key_env]})
        r.raise_for_status()
        return r.json()

    def _views(self, ids):
        out = {}
        for i in range(0, len(ids), 50):
            v = self._call("videos", part="statistics", id=",".join(ids[i:i + 50]))
            out.update({x["id"]: int(x.get("statistics", {}).get("viewCount", 0)) for x in v.get("items", [])})
        return out

    def _resolve(self, ch, known):
        """A channel's id, title and uploads playlist. Looked up once, then read from the cache file."""
        want = ch.get("id") or ch.get("handle") or ch["name"]
        if want in known:
            if "picture" not in known[want]:                         # remembered before pictures were kept: one cheap lookup by id
                try:
                    got = self._call("channels", part="snippet", id=known[want]["id"]).get("items", [])
                    thumbs = got[0]["snippet"].get("thumbnails", {}) if got else {}
                    known[want]["picture"] = (thumbs.get("medium") or thumbs.get("default") or {}).get("url")
                except Exception:
                    pass
            return known[want]
        if ch.get("id"):
            items = self._call("channels", part="snippet,contentDetails", id=ch["id"]).get("items", [])
        elif ch.get("handle"):
            items = self._call("channels", part="snippet,contentDetails", forHandle=ch["handle"]).get("items", [])
        else:
            found = self._call("search", part="snippet", type="channel", q=ch["name"], maxResults=5).get("items", [])
            found = [f for f in found if same_channel(ch["name"], f["snippet"].get("title", ""))]       # a search returns its best guess, not a match
            items = self._call("channels", part="snippet,contentDetails", id=found[0]["id"]["channelId"]).get("items", []) if found else []
        if not items:
            return None
        thumbs = items[0]["snippet"].get("thumbnails", {})
        known[want] = {"id": items[0]["id"], "title": items[0]["snippet"]["title"],
                       "uploads": items[0]["contentDetails"]["relatedPlaylists"]["uploads"],
                       "picture": (thumbs.get("medium") or thumbs.get("default") or {}).get("url")}
        return known[want]

    def _uploads(self, playlist, since):
        """A channel's videos, newest first, back to `since`."""
        out, token = [], None
        while len(out) < self.max_videos:
            page = self._call("playlistItems", part="snippet,contentDetails", playlistId=playlist, maxResults=50,
                              **({"pageToken": token} if token else {}))
            for it in page.get("items", []):
                when = (it["contentDetails"].get("videoPublishedAt") or it["snippet"]["publishedAt"])[:10]
                if when < since:
                    return out
                out.append((it["contentDetails"]["videoId"], when, it["snippet"].get("title", ""), it["snippet"].get("description", "")))
            token = page.get("nextPageToken")
            if not token:
                break
        return out

    def _from_channels(self, since):
        import json
        from pathlib import Path
        cache = Path(self.cache) if self.cache else None
        known = json.loads(cache.read_text()) if cache and cache.exists() else {}
        seen = set(known.pop("_transcribed", []))
        wanted = {ch.get("id") or ch.get("handle") or ch["name"]: ch for ch in self.channels}
        for want in list(known):                                     # no longer listed, or a name search that picked the wrong channel
            ch = wanted.get(want)
            if ch is None or (not ch.get("id") and not ch.get("handle") and not same_channel(ch["name"], known[want].get("title", ""))):
                self.retired.append(channel_key(known.pop(want)["id"]))
        start = min(pd.Timestamp(since), pd.Timestamp.now().normalize() - pd.Timedelta(days=self.channel_days)).strftime("%Y-%m-%d")
        rows, details, budget = [], [], self.max_transcripts

        def detail(ch, info, **more):
            return {"name": ch["name"], "title": info["title"], "id": info["id"], "key": channel_key(info["id"]),
                    "game": ch.get("game") or None, "url": f"https://www.youtube.com/channel/{info['id']}",
                    "picture": info.get("picture"), "ok": True, **more}

        for ch in self.channels:
            info = None
            try:
                info = self._resolve(ch, known)
                if not info:
                    details.append({"name": ch["name"], "ok": False, "error": "channel not found"})
                    continue
                vids = self._uploads(info["uploads"], start)
                views = self._views([v[0] for v in vids])
                heard = 0
                for vid, when, title, desc in vids:
                    said = ""
                    if self.transcripts and budget > 0 and vid not in seen:      # each video is transcribed once
                        said = self._transcript(vid); budget -= 1; seen.add(vid); heard += bool(said)
                    rows.append(("youtube", vid, when, info["id"], f"{title} {desc} {said}", ch.get("game") or None,
                                 f"https://www.youtube.com/watch?v={vid}", views.get(vid, 0)))
                details.append(detail(ch, info, videos=len(vids), transcripts=heard))
            except Exception as e:                                   # one channel must not sink the others
                if info:                                             # known from an earlier day: its stored videos still count
                    details.append(detail(ch, info, videos=None, transcripts=0, stale=f"{type(e).__name__}"))
                else:
                    details.append({"name": ch["name"], "ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"})
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({**known, "_transcribed": sorted(seen)[-5000:]}, indent=1))
        self.details = details
        return rows

    def fetch(self, since):
        if not self._get and not os.environ.get(self.key_env):
            raise RuntimeError(f"set {self.key_env} to a YouTube Data API key")
        rows = self._from_channels(since) if self.channels else []
        have = {r[1] for r in rows}
        after = pd.Timestamp(since).strftime("%Y-%m-%dT00:00:00Z")
        self.failed = []
        for q in self.queries:
            try:
                items = self._call("search", part="snippet", q=q["q"], type="video", order="date", publishedAfter=after,
                                   maxResults=self.max_results).get("items", [])
                views = self._views([i["id"]["videoId"] for i in items])
            except Exception as e:                                   # usually the day's search quota: keep everything else
                self.failed.append(f"{q['q']}: {type(e).__name__}")
                if not rows and not self.channels:
                    raise
                continue
            for i in items:
                sn, vid = i["snippet"], i["id"]["videoId"]
                if vid in have:                                      # already read from its channel, with more detail
                    continue
                rows.append(("youtube", vid, sn["publishedAt"][:10], sn.get("channelId"), f"{sn.get('title', '')} {sn.get('description', '')}",
                             q.get("game"), f"https://www.youtube.com/watch?v={vid}", views.get(vid, 0)))
        return pd.DataFrame(rows, columns=POST_COLS)


class TrendsSource:
    """Google Trends search interest via pytrends. Returns a search_interest table, not posts.
    Unofficial and rate-limited: keep max_cards small and expect it to fail sometimes."""
    name = "trends"
    is_series = True

    def __init__(self, max_cards=50, geo="US", suffix="", **_):
        self.max_cards, self.geo, self.suffix = max_cards, geo, suffix

    def fetch_series(self, cards, since):
        from pytrends.request import TrendReq
        c = normalize_cards(cards).drop_duplicates("name").head(self.max_cards)
        py = TrendReq(hl="en-US", tz=0)
        frame = f"{pd.Timestamp(since).strftime('%Y-%m-%d')} {pd.Timestamp.now().strftime('%Y-%m-%d')}"
        rows = []
        for i in range(0, len(c), 5):                               # Trends compares at most 5 terms at once
            part = c.iloc[i:i + 5]
            terms = [f"{n} {self.suffix}".strip() for n in part["name"]]
            py.build_payload(terms, timeframe=frame, geo=self.geo)
            df = py.interest_over_time()
            for term, cid in zip(terms, part["card_id"]):
                if term in df.columns:
                    rows += [(cid, d.strftime("%Y-%m-%d"), float(v)) for d, v in df[term].items()]
        return pd.DataFrame(rows, columns=["card_id", "date", "search_interest"])


class WikipediaSource:
    """Daily Wikipedia page views for the characters behind the most-printed cards, through the official Wikimedia
    pageviews API (free, no key). A character with its own article gets a 0..100 attention series, and every tracked
    single of that character carries it as search interest. Cards that also have Google Trends data keep that."""
    name = "wikipedia"
    is_series = True
    API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user"
    SUFFIX = re.compile(r"\s+(v|vmax|vstar|ex|gx|v-union|lv\.? ?x|break|prime|star)$", re.I)

    def __init__(self, max_subjects=60, days=90, min_daily_views=200, pause=0.2, session=None, **_):
        self.max_subjects, self.days, self.min_views, self.pause, self.session = max_subjects, days, min_daily_views, pause, session

    @classmethod
    def title(cls, subject):
        """'Monkey.D.Luffy' -> 'Monkey D. Luffy', 'Umbreon V' -> 'Umbreon'."""
        t = re.sub(r"(?<=\w\w)\.(?=\w)", " ", str(subject)).strip()      # Monkey.D -> Monkey D
        t = re.sub(r"\b(\w)\.(?=\w)", r"\1. ", t)                       # D.Luffy -> D. Luffy
        t = cls.SUFFIX.sub("", t)
        t = re.sub(r"\s+[XY]$", "", t)                                    # Mega Charizard X
        t = re.sub(r"^(mega|dark|shining|radiant|team rocket's|hisuian|galarian|alolan|paldean) ", "", t, flags=re.I)
        return re.sub(r"\s+", " ", t).strip()

    def fetch_series(self, cards, since):
        import time
        from urllib.parse import quote
        session = self.session
        if session is None:
            import requests
            session = requests.Session()
        c = normalize_cards(cards)
        c = c[(c.get("product_type", "single") == "single") & (c["subject"].astype(str) != "")]
        c = c.assign(title=c["subject"].map(self.title))
        c = c[c["title"].str.len() >= 4]
        top = c.groupby("title")["card_id"].nunique().sort_values(ascending=False).head(self.max_subjects).index
        end = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timedelta(days=1)
        start = min(pd.Timestamp(since), end - pd.Timedelta(days=self.days))
        rows = []
        for title in top:
            url = f"{self.API}/{quote(title.replace(' ', '_'), safe='')}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
            r = session.get(url, timeout=30, headers={"User-Agent": "cardquant/0.1 (+https://github.com/suryaj13/cardquant)"})
            time.sleep(self.pause)
            if r.status_code != 200:                           # no article under that name
                continue
            items = r.json().get("items") or []
            views = [(i["timestamp"][:8], float(i["views"])) for i in items]
            if not views or sum(v for _, v in views) / len(views) < self.min_views:
                continue                                       # a redirect or a stub: too quiet to mean anything
            peak = max(v for _, v in views) or 1.0
            for cid in c.loc[c["title"] == title, "card_id"]:
                rows += [(cid, f"{d[:4]}-{d[4:6]}-{d[6:]}", round(100 * v / peak, 1)) for d, v in views]
        return pd.DataFrame(rows, columns=["card_id", "date", "search_interest"])


SOURCES = {"wikipedia": WikipediaSource, "csv": CSVSource, "rss": RSSSource, "reddit": RedditSource, "youtube": YouTubeSource, "trends": TrendsSource}


def collect(config, cards, since, scorer=tone_of, sources=None):
    """Run every enabled source. A source that raises is skipped and reported; the rest still run.

    config: {"csv": {...}, "rss": {...}, ...}; a section with enabled = false is skipped.
    sources: optional {name: instance} to inject (used in tests).
    Returns (linked posts, search_interest, report).
    """
    built = dict(sources or {})
    for name, opts in (config or {}).items():
        if name in SOURCES and opts.get("enabled", True) and name not in built:
            built[name] = SOURCES[name](**{k: v for k, v in opts.items() if k != "enabled"})
    posts, series, report = [], [], []
    for name, src in built.items():
        try:
            if getattr(src, "is_series", False):
                df = src.fetch_series(cards, since)
                series.append(df)
                report.append({"source": name, "ok": True, "rows": int(len(df)), "kind": "search interest"})
            else:
                df = src.fetch(since)
                posts.append(df)
                report.append({"source": name, "ok": True, "rows": int(len(df)), "kind": "posts",
                               **({"details": src.details} if getattr(src, "details", None) else {}),
                               **({"retired": src.retired} if getattr(src, "retired", None) else {}),
                               **({"failed": src.failed} if getattr(src, "failed", None) else {})})
        except Exception as e:                                       # one bad source must not sink the run
            report.append({"source": name, "ok": False, "error": f"{type(e).__name__}: {e}"})
    raw = pd.concat(posts, ignore_index=True) if posts else pd.DataFrame(columns=POST_COLS)
    linked = link_posts(raw, cards, scorer)
    interest = pd.concat(series, ignore_index=True) if series else pd.DataFrame(columns=["card_id", "date", "search_interest"])
    report.append({"source": "all", "ok": True, "rows": int(len(raw)), "kind": "posts fetched",
                   "linked_to_cards": int(linked["post_id"].nunique()) if len(linked) else 0})
    return linked, interest, report
