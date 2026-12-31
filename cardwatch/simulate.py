"""Synthetic card market with known ground truth.

Generates every input table the engine needs, with four kinds of injected event:
  organic   real demand: many buyers, broad chatter, price sticks
  buyout    one buyer clears cheap supply, relists high from a new account
  ghost     unpaid orders pull cheap listings off the site for a few days
  fakecomp  1-3 sales far above market between new accounts
Numbers produced on this data validate the pipeline. They say nothing about real markets.
"""
import numpy as np
import pandas as pd

VENUES = np.array(["tcgplayer", "ebay", "cardmarket"])
VENUE_P = [0.6, 0.3, 0.1]
VENUE_OFF = {"tcgplayer": 1.0, "ebay": 1.04, "cardmarket": 0.97}
# Per-game flavour: id prefix, share of cards with a use index, calendar events (kind, chance, note).
GAME_SIM = {
    "one_piece": {"label": "One Piece", "prefix": "OP", "set": "OP", "play_p": 0.20, "pop": 5.0,
                  "rarities": ["SR", "SEC", "Alt Art", "Promo", "Manga"], "variants": ["Raw"], "subject": "Character",
                  "events": [("reprint", 0.15, "rumored or announced reprint"), ("ban", 0.05, "on the ban/restriction watch list")]},
    "magic": {"label": "Magic: The Gathering", "prefix": "MTG", "set": "MTG", "play_p": 0.35, "pop": 4.0,
              "rarities": ["Rare", "Mythic", "Borderless", "Reserved"], "variants": ["Normal", "Foil"], "subject": "",
              "events": [("reprint", 0.25, "rumored or announced reprint"), ("ban", 0.06, "on the ban watch list"),
                         ("rotation", 0.10, "leaves Standard at rotation")]},
    "pokemon": {"label": "Pokémon", "prefix": "PKM", "set": "PKM", "play_p": 0.08, "pop": 6.5,
                "rarities": ["Illustration Rare", "Special Illustration", "Secret", "Promo"],
                "variants": ["Raw", "PSA 9", "PSA 10"], "subject": "Pokemon",
                "events": [("reprint", 0.15, "set is being reprinted"), ("rotation", 0.15, "rotates out of Standard")]},
    "sports": {"label": "Sports cards", "prefix": "SPT", "set": "SPT", "play_p": 1.0, "pop": 6.5,
               "rarities": ["Base", "Refractor", "Auto", "Patch Auto"], "variants": ["Raw", "PSA 9", "PSA 10", "BGS 9.5"],
               "subject": "Player",
               "events": [("new_release", 0.20, "new flagship product releases"), ("injury", 0.05, "player is on the injury report")]},
}
KINDS = ["none", "organic", "buyout", "ghost", "fakecomp"]
KIND_P = [0.50, 0.20, 0.12, 0.08, 0.10]


def simulate(n_cards=200, days=150, seed=7, start="2026-08-01", games=("one_piece", "magic", "pokemon", "sports"), sealed=None):
    """sealed: number of sealed products (packs and boxes) to add on top of n_cards singles; default n_cards // 10."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days)
    dates = idx.strftime("%Y-%m-%d").to_numpy()
    seller_age = rng.integers(200, 3000, size=3000)
    t = np.arange(days)
    off = np.vectorize(VENUE_OFF.get)
    Lc, Sc = [], []                       # column chunks for listings and sales
    cards, buylist, sent, play_rows, cal, truth, pop_rows, src_rows, search_rows = [], [], [], [], [], [], [], [], []
    SRC = np.array(["reddit", "youtube", "forums"])

    n_sealed = n_cards // 10 if sealed is None else sealed
    set_singles, set_rates, contents = {}, {}, []
    for c in range(n_cards + n_sealed):
        is_sealed = c >= n_cards
        gkey = games[c % len(games)]; G = GAME_SIM[gkey]
        cid = f"{G['prefix']}-{c:04d}"
        rarity = str(rng.choice(G["rarities"])); variant = str(rng.choice(G["variants"]))
        subject = f"{G['subject']} {rng.integers(1, 30)}" if G["subject"] else ""
        reprintable = 0 if rarity == "Reserved" or gkey == "sports" else 1
        print_run = int(rng.choice([10, 25, 50, 99, 199, 499])) if gkey == "sports" and rng.random() < 0.4 else None
        rookie = int(gkey == "sports" and rng.random() < 0.3)
        set_code = f"{G['set']}{rng.integers(1, 14):02d}"
        name, ptype, packs, in_print, sealed_fair = f"Card {c:04d}", "single", None, None, None
        if is_sealed:                                   # a pack or box of a set that already has singles
            mine = sorted(k for k in set_singles if k[0] == gkey and len(set_singles[k]) >= 2)
            if not mine:
                continue
            skey = mine[((c - n_cards) // len(games)) % len(mine)]
            set_code = skey[1]
            if skey not in set_rates:
                set_rates[skey] = rng.uniform(0.01, 0.08, len(set_singles[skey]))
                contents += [(set_code, G["label"], scid, round(float(r_), 4)) for r_, (scid, _) in zip(set_rates[skey], set_singles[skey])]
            ev = float(sum(r_ * f_ for r_, (_, f_) in zip(set_rates[skey], set_singles[skey])))
            ptype = "pack" if rng.random() < 0.3 else "box"
            packs = 1 if ptype == "pack" else int(rng.choice([12, 24, 36]))
            in_print = int(rng.random() < 0.5)
            sealed_fair = max(2.0, packs * ev * (rng.uniform(0.75, 1.15) if in_print else rng.uniform(1.2, 2.5)))
            cid = f"{G['prefix']}-{'PACK' if ptype == 'pack' else 'BOX'}{c - n_cards:03d}"
            name = f"{set_code} Booster Pack" if ptype == "pack" else f"{set_code} Booster Box {packs}ct"
            rarity, variant, subject, print_run, rookie, reprintable = "Sealed", "Sealed", "", None, 0, 1
        fair0 = sealed_fair if is_sealed else float(np.clip(rng.lognormal(2.8, 0.9), 2, 800))
        if not is_sealed:
            set_singles.setdefault((gkey, set_code), []).append((cid, fair0))
        fair = fair0 * np.exp(np.cumsum(rng.normal(0, 0.004, days)))
        L0 = int(np.clip(rng.lognormal(3.0, 0.9), 4, 150))
        if print_run:
            L0 = min(L0, max(3, print_run // 5))            # a /50 card can't have 100 copies listed
        pool = rng.choice(3000, size=max(3, int(L0 * 0.7)), replace=False)
        w = 1 / (np.arange(len(pool)) + 1) ** 0.8
        w /= w.sum()
        v0 = float(np.clip(L0 * rng.uniform(0.03, 0.12), 0.15, 12))
        spread = rng.uniform(0.08, 0.3)
        play0 = rng.uniform(0.02, 0.3) if rng.random() < G["play_p"] and not is_sealed else 0.0
        m0 = float(np.clip(v0 * rng.uniform(0.5, 3), 0.2, 30))
        cards.append((cid, name, G["label"], set_code, rarity, subject, variant, reprintable, print_run, rookie,
                      ptype, packs, in_print))

        mult = np.ones(days); real = np.ones(days); depth = np.ones(days); volm = np.ones(days)
        ment = np.ones(days); ratio = np.full(days, 0.75); play = np.full(days, play0); tone = np.full(days, 0.1)
        mshare = np.zeros(days); extra = {}; d = -1
        kp = np.array(KIND_P)
        kp[2:] *= 2.2 if L0 <= 12 else 0.4 if L0 >= 50 else 1.0   # thin cards are cheaper to attack
        kind = rng.choice(KINDS, p=kp / kp.sum())
        if kind != "none":
            d = int(rng.integers(45, days - 40))
            after = np.clip(t - d, 0, None); on = t >= d
            ladder = np.sort(fair[d] * np.exp(np.abs(rng.normal(0, spread, L0))))
            if kind == "organic":
                J = rng.uniform(1.5, 3.0)
                real = np.where(on, 1 + (J - 1) * np.clip((t - d + 1) / rng.integers(2, 7), 0, 1), 1.0)
                mult = real.copy()
                depth = np.where(on, 1 - rng.uniform(0.25, 0.5) * np.exp(-((t - d - 6) ** 2) / 40.0)
                                 + 0.2 * np.clip(after / 30, 0, 1), 1.0)
                volm = np.where(on & (after < 14), rng.uniform(3, 6), np.where(on, 1.5, 1.0))
                ment = np.where(on & (after < 10), rng.uniform(4, 8), 1.0)
                ratio = np.where(on, 0.8, 0.75)
                tone = np.where(on & (after < 10), 0.5, 0.1)
                if rng.random() < 0.5:
                    play = np.where(on, play0 + rng.uniform(0.05, 0.25), play0)
                if rng.random() < 0.7:
                    cal.append((cid, dates[d - int(rng.integers(0, 5))], "catalyst", 1.0,
                                "tournament result or new-set synergy"))
            elif kind == "buyout":
                q = rng.uniform(0.1, 0.4)
                depth = np.where(on, q + (1 - q) * np.clip(after / rng.uniform(25, 40), 0, 1), 1.0)
                Jm, half = rng.uniform(1.8, 3.5), rng.uniform(8, 18)
                mult = np.where(on, 1.15 + (Jm - 1.15) * 0.5 ** (after / half), 1.0)
                volm = np.where(on, 0.4, 1.0)
                mshare = np.where(on, rng.uniform(0.35, 0.6) * 0.5 ** (after / (half * 1.5)), 0.0)
                removed = max(2, int(L0 * (1 - q)))
                extra[d] = [(p, f"b_manip_{c}", "settled", f"s{rng.choice(pool)}") for p in ladder[:removed]]
                if rng.random() < 0.5:
                    ment = np.where(on & (after < 5), 5.0, 1.0)
                    ratio = np.where(on & (after < 5), 0.15, 0.75)
                    tone = np.where(on & (after < 5), 0.85, 0.1)
            elif kind == "ghost":
                g = int(rng.integers(5, 11)); win = on & (t < d + g)
                q = rng.uniform(0.15, 0.4)
                depth = np.where(win, q, 1.0)
                mult = np.where(win, rng.uniform(1.8, 2.6), np.where(t >= d + g, 1.05, 1.0))
                volm = np.where(win, 0.3, 1.0)
                mshare = np.where(win, rng.uniform(0.35, 0.6), 0.0)
                n = max(2, int(L0 * (1 - q) / 2)); k = int(rng.integers(3, 7))
                for j, p in enumerate(ladder[:n]):
                    extra.setdefault(d + (j % 2), []).append((p, f"b_new_{c}_{j % k}", "cancelled", f"s{rng.choice(pool)}"))
            else:  # fakecomp
                for j in range(int(rng.integers(1, 4))):
                    extra.setdefault(d + int(rng.integers(0, 2)), []).append(
                        (fair[d] * rng.uniform(2.5, 5.0), f"b_new_{c}_{j % 2}",
                         "settled" if rng.random() < 0.5 else "cancelled", f"s_new_{c}"))
            truth.append((cid, dates[d], d, kind))

        for ekind, chance, note in G["events"]:
            if rng.random() < chance and not (ekind == "reprint" and not reprintable):
                cal.append((cid, (idx[-1] + pd.Timedelta(days=int(rng.integers(10, 80)))).strftime("%Y-%m-%d"),
                            ekind, round(rng.uniform(0.2, 0.8), 2), note))

        for i in range(days):
            n = max(1, int(round(L0 * depth[i] * np.exp(rng.normal(0, 0.06)))))
            px = np.sort(fair[i] * mult[i] * np.exp(np.abs(rng.normal(0, spread, n))))
            sel = rng.choice(pool, size=n, p=w)
            sellers = np.char.add("s", sel.astype(str)).astype(object)
            ages = seller_age[sel].copy()
            k = int(round(mshare[i] * n))
            if k:
                sellers[:k] = f"s_new_{c}"; ages[:k] = 3 + (i - d)
            ven = rng.choice(VENUES, size=n, p=VENUE_P)
            Lc.append((np.full(n, cid, object), np.full(n, dates[i], object), ven.astype(object), sellers,
                       np.round(px * off(ven), 2), np.ones(n, int), ages))
            no = int(rng.poisson(v0 * volm[i]))
            sp = list(fair[i] * mult[i] * np.exp(rng.normal(0, 0.04, no)))
            sb = [f"b{x}" for x in rng.integers(0, 20000, no)]
            ss = list(np.where(rng.random(no) < 0.97, "settled", "cancelled"))
            sl = [f"s{x}" for x in rng.choice(pool, size=no, p=w)]
            for p, b, s, who in extra.get(i, []):
                sp.append(p); sb.append(b); ss.append(s); sl.append(who)
            m = len(sp)
            if m:
                Sc.append((np.full(m, cid, object), np.full(m, dates[i], object),
                           rng.choice(VENUES, size=m, p=VENUE_P).astype(object), np.round(sp, 2),
                           np.ones(m, int), np.array(sb, object), np.array(ss, object), np.array(sl, object)))

        lag = np.r_[np.ones(5), real[:-5]]
        bl = 0.6 * fair * lag * (1 + rng.normal(0, 0.02, days))
        mentions = rng.poisson(m0 * ment)
        authors = rng.binomial(mentions, ratio)
        tn = np.clip(tone + rng.normal(0, 0.1, days), -1, 1)
        one_source = ratio < 0.3                                   # manufactured hype lives on a single source
        manip_talk = rng.binomial(mentions, np.where((mult > 1.3) & (real < 1.1), 0.25, 0.005))
        search = np.clip(rng.uniform(15, 50) * np.where(real > 1.05, ment ** 0.6, 1.0) * np.exp(rng.normal(0, 0.15, days)), 0, 100)
        pg = rng.uniform(0.006, 0.012) if rng.random() < 0.1 else rng.uniform(0, 0.003)   # a few cards get a grading wave
        pop = (rng.lognormal(G["pop"], 1) * np.exp(pg * t)).astype(int)
        if print_run:
            pop = np.minimum(pop, print_run)
        pl = np.clip(play + rng.normal(0, 0.005, days) * (play > 0), 0, 1)
        for i in range(days):
            buylist.append((cid, dates[i], round(float(bl[i]), 2)))
            sent.append((cid, dates[i], int(mentions[i]), int(authors[i]), round(float(tn[i]), 3), int(manip_talk[i])))
            search_rows.append((cid, dates[i], round(float(search[i]), 1)))
            if mentions[i]:
                split = rng.multinomial(int(mentions[i]), [0.9, 0.05, 0.05] if one_source[i] else [0.5, 0.2, 0.3])
                for sname, k in zip(SRC, split):
                    if k:
                        src_rows.append((cid, dates[i], sname, int(k), max(1, int(round(k * authors[i] / mentions[i]))), round(float(tn[i]), 3)))
            if not is_sealed:                       # sealed product isn't graded
                pop_rows.append((cid, dates[i], int(pop[i])))
            play_rows.append((cid, dates[i], round(float(pl[i]), 4)))

    def cat(chunks, cols):
        return pd.DataFrame({col: np.concatenate([ch[j] for ch in chunks]) for j, col in enumerate(cols)})

    return {
        "cards": pd.DataFrame(cards, columns=["card_id", "name", "game", "set_code", "rarity", "subject", "variant",
                                               "reprintable", "print_run", "rookie", "product_type", "packs", "in_print"]),
        "set_contents": pd.DataFrame(contents, columns=["set_code", "game", "card_id", "pull_rate"]),
        "listings": cat(Lc, ["card_id", "date", "venue", "seller_id", "price", "qty", "seller_age_days"]),
        "sales": cat(Sc, ["card_id", "date", "venue", "price", "qty", "buyer_id", "status", "seller_id"]),
        "buylist": pd.DataFrame(buylist, columns=["card_id", "date", "price"]),
        "sentiment": pd.DataFrame(sent, columns=["card_id", "date", "mentions", "unique_authors", "tone", "manip_mentions"]),
        "sentiment_sources": pd.DataFrame(src_rows, columns=["card_id", "date", "source", "mentions", "unique_authors", "tone"]),
        "search_interest": pd.DataFrame(search_rows, columns=["card_id", "date", "search_interest"]),
        "population": pd.DataFrame(pop_rows, columns=["card_id", "date", "graded_total"]),
        "play": pd.DataFrame(play_rows, columns=["card_id", "date", "deck_share"]),
        "calendar": pd.DataFrame(cal, columns=["card_id", "date", "kind", "probability", "note"]),
        "truth": pd.DataFrame(truth, columns=["card_id", "date", "day_index", "kind"]),
    }


def simulate_price_only(n_cards=300, days=120, seed=11, start="2026-09-01"):
    """A price-only market shaped like TCGplayer data (market, lowest and typical listing per day; nothing else),
    with known events, to check what the model can and cannot tell from prices alone.

    Events: real_move (the sales-based market price steps up and holds, listings follow), ask_spike (cheap copies
    are bought out, so the lowest listing jumps while the market price barely moves, then it reverts) and
    pump_dump (the market price runs up over a few days on thin trading and gives most of it back).
    Returns (price history frame for ingest.from_price_history, truth frame)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d").to_numpy()
    games = ["Magic: The Gathering", "Pokémon", "One Piece"]
    frames, truth = [], []
    for c in range(n_cards):
        active = rng.uniform(0.08, 0.95)                      # share of days the market price changes
        steps = rng.normal(0, 0.018, days) * (rng.random(days) < active)
        level = float(np.clip(rng.lognormal(3.0, 1.0), 5, 2500))
        low_ratio = np.clip(rng.uniform(0.65, 0.95) + rng.normal(0, 0.02, days), 0.4, 1.0)
        mid_ratio = rng.uniform(1.02, 1.35)
        kind, day = "none", None
        u = rng.random()
        if u < 0.10:
            kind, day = "real_move", int(rng.integers(55, days - 25))
            steps[day:day + 3] += rng.uniform(0.45, 0.9) / 3
        elif u < 0.20:
            kind, day = "ask_spike", int(rng.integers(55, days - 25))
        elif u < 0.28:
            kind, day = "pump_dump", int(rng.integers(55, days - 30))
            up = rng.uniform(0.6, 1.1)
            steps[day:day + 4] += up / 4
            steps[day + 8:day + 20] -= up * rng.uniform(0.7, 0.95) / 12
        market = level * np.exp(np.cumsum(steps))
        low = market * low_ratio
        mid = market * mid_ratio
        if kind == "ask_spike":
            n = int(rng.integers(8, 18))
            low[day:day + n] = market[day:day + n] * rng.uniform(1.6, 2.2)
            mid[day:day + n] = market[day:day + n] * rng.uniform(1.9, 2.6)
        if kind == "pump_dump":
            mid[day:day + 10] = market[day:day + 10] * rng.uniform(1.5, 1.9)
        sealed = c % 6 == 0
        frames.append(pd.DataFrame({
            "card_id": f"px{c:04d}", "date": dates, "price": market.round(2), "low_price": low.round(2), "mid_price": mid.round(2),
            "name": f"Sample Set {c % 30:02d} Booster Box" if sealed else f"Sample Card {c:04d}", "game": games[c % 3],
            "set_code": f"SS{c % 30:02d}", "rarity": "Sealed" if sealed else "Rare", "subject": "" if sealed else f"Sample Card {c:04d}",
            "variant": "Sealed" if sealed else "Normal", "product_type": "box" if sealed else "single"}))
        truth.append((f"px{c:04d}", kind, None if day is None else dates[day], day))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(truth, columns=["card_id", "kind", "date", "day"])
