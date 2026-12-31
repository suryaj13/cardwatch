"""Per-game profiles. The pipeline is the same for every game; a profile adjusts what matters.

Each profile sets:
  weight_x        multipliers on score components (renormalised inside each sub-score)
  severity        which calendar events are risks for this game, and how hard they hit
  targets         what "normal" trading looks like (high-end sports cards trade far less often)
  price_band      the default "mid-priced" band for callouts
  wording         how the play signal is described ("tournament play" vs "player performance")

The `deck_share` input is a 0..1 use index: share of top tournament decks for card games,
a player-performance index for sports cards.

Optional card attributes (columns in cards.csv) that any game can use:
  subject       character or player, for filtering and concentration checks
  variant       printing or grade, e.g. "Foil", "PSA 10"; each variant is its own card row
  reprintable   0 if the card can never be reprinted (e.g. Magic's Reserved List)
  print_run     number of copies that exist, for serial-numbered cards
  rookie        1 for rookie cards
"""
import re

BASE = {
    "label": "Other", "weight_x": {},
    "severity": {"reprint": 0.5, "ban": 0.6, "rotation": 0.4},
    "sales_depth_target": 60, "dry_scale": 30, "cadence_target": 1.0,
    "price_band": (20, 300),
    "play_noun": "tournament play",
    "play_pro": "played in {x:.0%} of top tournament decks",
    "play_none": "no tournament play, so demand rests on collectors alone",
    "play_down": "tournament play is down {x:.0f} points in 30 days",
    "play_rose": "tournament deck share rose {x:.0f} points",
    "no_event": "no reprint, ban or rotation risk recorded for the next 90 days",
    "subject_noun": "character",
}

PROFILES = {
    "default": BASE,
    "one_piece": {**BASE, "label": "One Piece"},
    "magic": {
        **BASE, "label": "Magic: The Gathering",
        # Playability across formats drives Magic prices; reprints are frequent and hit hard.
        "weight_x": {"play_demand": 1.5, "graded_supply_steady": 0.3, "buylist_support": 1.2},
        "severity": {"reprint": 0.6, "ban": 0.6, "rotation": 0.4},
        "price_band": (10, 300),
    },
    "pokemon": {
        **BASE, "label": "Pokémon",
        # Mostly a collector market: play matters little, graded supply and sentiment matter more.
        "weight_x": {"play_demand": 0.3, "graded_supply_steady": 1.6, "broad_chatter": 1.3, "chatter_tone": 1.3},
        "severity": {"reprint": 0.4, "ban": 0.2, "rotation": 0.1},
        "price_band": (20, 500),
        "play_none": "no tournament play; demand is collectors only, which is normal for this game",
    },
    "sports": {
        **BASE, "label": "Sports cards",
        # No tournament play; the use index is player performance. Auction non-payment and shill
        # bidding are the main abuse, single cards trade rarely, and graded population is central.
        "weight_x": {"graded_supply_steady": 1.6, "sales_complete": 1.5, "no_wash_pairs": 1.3,
                     "venue_spread": 0.6, "cross_site_agreement": 0.6, "restock_rate": 0.6},
        "severity": {"new_release": 0.2, "injury": 0.5, "suspension": 0.5, "retirement": 0.3},
        "sales_depth_target": 20, "dry_scale": 60, "cadence_target": 0.4,
        "price_band": (50, 1500),
        "play_noun": "player performance",
        "play_pro": "player performance index at {x:.0%}",
        "play_none": "weak recent player performance behind the card",
        "play_down": "player performance index is down {x:.0f} points in 30 days",
        "play_rose": "player performance index rose {x:.0f} points",
        "no_event": "no injury, suspension or new-release risk recorded for the next 90 days",
        "subject_noun": "player",
    },
}

_ALIASES = {
    "one_piece": ["one piece", "optcg", "one piece card game", "one piece tcg"],
    "magic": ["magic", "mtg", "magic the gathering"],
    "pokemon": ["pokemon", "pokemon tcg", "pokemon japan", "ptcg"],
    "sports": ["sports", "sports cards", "basketball", "baseball", "football", "soccer", "hockey", "nba", "nfl", "mlb",
               "nhl", "f1", "ufc", "wrestling", "golf", "tennis"],
}
_LOOKUP = {a: k for k, names in _ALIASES.items() for a in names}
ALL_RISK_KINDS = sorted({k for p in PROFILES.values() for k in p["severity"]})


def game_key(name):
    """Map any spelling of a game ('Pokémon', 'MTG', 'Basketball') to a profile key."""
    s = str(name or "").lower().replace("é", "e")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if s in PROFILES:
        return s
    if s.replace(" ", "_") in PROFILES:
        return s.replace(" ", "_")
    return _LOOKUP.get(s, "default")


def profile(name):
    return PROFILES[game_key(name)]


def component_weights(base, key):
    """Apply a profile's multipliers to the base component weights and renormalise each sub-score."""
    mult = PROFILES[key]["weight_x"]
    out = {}
    for sub, comps in base.items():
        w = {c: v * mult.get(c, 1.0) for c, v in comps.items()}
        total = sum(w.values())
        out[sub] = {c: v / total for c, v in w.items()}
    return out


# Where to check an asset yourself. "official" is the publisher's own card database; "listing" is a marketplace.
# A card row can carry its own official_url and listing_url (exact pages); these search links are the fallback.
LINKS = {
    "one_piece": {"official": ("Bandai card list", "https://en.onepiece-cardgame.com/cardlist/?freewords={q}"),
                  "listing": ("TCGplayer", "https://www.tcgplayer.com/search/one-piece-card-game/product?q={q}")},
    "magic": {"official": ("Wizards Gatherer", "https://gatherer.wizards.com/Pages/Search/Default.aspx?name=+[{q}]"),
              "listing": ("TCGplayer", "https://www.tcgplayer.com/search/magic/product?q={q}")},
    "pokemon": {"official": ("Pokémon card database", "https://www.pokemon.com/us/pokemon-tcg/pokemon-cards?cardName={q}"),
                "listing": ("TCGplayer", "https://www.tcgplayer.com/search/pokemon/product?q={q}")},
    "sports": {"official": None,          # no single publisher database covers sports cards
               "listing": ("eBay", "https://www.ebay.com/sch/i.html?_nkw={q}")},
    "default": {"official": None, "listing": ("eBay", "https://www.ebay.com/sch/i.html?_nkw={q}")},
}


def _web(url):
    u = str(url or "").strip()
    return u if u.lower().startswith(("https://", "http://")) else ""


def links_for(card):
    """Two links per asset: the publisher's page and a place it is listed for sale.
    exact=True means the row supplied the page itself; False means it is a search for the name."""
    from urllib.parse import quote_plus
    prof = LINKS.get(card.get("game_key") or game_key(card.get("game")), LINKS["default"])
    sealed = (card.get("product_type") or "single") != "single"
    official_q = quote_plus(str(card.get("subject") or card.get("name") or "")) if not sealed else ""
    listing_q = quote_plus(" ".join(str(card.get(k) or "") for k in ("name", "set_code")).strip())
    out = []
    for kind, q in (("official", official_q), ("listing", listing_q)):
        own = _web(card.get(f"{kind}_url"))
        if own:
            host = own.split("/")[2].removeprefix("www.")
            out.append({"kind": kind, "label": host, "url": own, "exact": True})
        elif prof[kind] and q:
            out.append({"kind": kind, "label": prof[kind][0], "url": prof[kind][1].format(q=q), "exact": False})
    return out


def image_for(card):
    """A picture of the asset, loaded by the page straight from its source. Nothing is copied or re-hosted.
    Uses the row's own image_url, else a marketplace product id, else a Scryfall id (Magic). None if unknown."""
    own = _web(card.get("image_url"))
    if own.startswith("https://"):
        return {"url": own, "source": own.split("/")[2].removeprefix("www.")}
    def ident(key, pattern):
        v = card.get(key)
        v = "" if v is None or v != v else str(v).strip()
        if v.endswith(".0"):
            v = v[:-2]
        return v if re.fullmatch(pattern, v) else ""
    tcg = ident("tcgplayer_id", r"\d{1,12}")
    if tcg:
        return {"url": f"https://product-images.tcgplayer.com/fit-in/437x437/{tcg}.jpg", "source": "TCGplayer"}
    sf = ident("scryfall_id", r"[0-9a-fA-F-]{36}")
    if sf:
        return {"url": f"https://api.scryfall.com/cards/{sf}?format=image&version=normal", "source": "Scryfall"}
    return None


def describe():
    return [{"key": k, "label": p["label"], "weight_multipliers": p["weight_x"], "event_risks": p["severity"],
             "default_callout_price_band": list(p["price_band"]), "play_signal": p["play_noun"],
             "subject": p["subject_noun"]}
            for k, p in PROFILES.items() if k != "default"]
