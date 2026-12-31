"""SQLite storage. Every table is a plain DataFrame round trip; dates are ISO strings."""
import json
import sqlite3
import pandas as pd

INPUT_TABLES = ["cards", "listings", "sales", "buylist", "sentiment", "play", "calendar", "population", "sentiment_sources", "search_interest", "set_contents", "quotes", "truth"]
INDEXES = {"listings": ["card_id", "date"], "sales": ["card_id", "date"], "daily": ["card_id", "date"],
           "sales_marked": ["card_id"], "spikes": ["card_id"], "scores": ["card_id"], "score_history": ["card_id"], "alerts": ["card_id"],
           "backtest_panel": ["card_id"], "signals": ["card_id"], "trades": ["card_id"]}


def connect(path):
    return sqlite3.connect(path)


def save(con, name, df):
    df.to_sql(name, con, if_exists="replace", index=False)
    if name in INDEXES:
        con.execute(f"CREATE INDEX IF NOT EXISTS ix_{name} ON {name} ({', '.join(INDEXES[name])})")
    con.commit()


def load(con, name, where="", params=()):
    if not has(con, name):
        return pd.DataFrame()
    return pd.read_sql(f"SELECT * FROM {name} {where}", con, params=params)


def query(con, sql, params=()):
    return pd.read_sql(sql, con, params=params)


def has(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def save_meta(con, key, value):
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps(value)))
    con.commit()


def load_meta(con, key, default=None):
    if not has(con, "meta"):
        return default
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default
