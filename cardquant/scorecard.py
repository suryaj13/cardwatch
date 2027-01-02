"""Public track record: what happened after every label.

giveback = share of the spike that was gone 30 days later, measured against the clean
price: (spike_price - clean_price_30d_later) / (spike_price - baseline).
1.0 means the price fell all the way back; 0.0 means it held.
This needs no ground truth, so it works on real data.
"""
import numpy as np
import pandas as pd

HORIZON = 30


def add_outcomes(spikes, daily, dates):
    if spikes.empty:
        return spikes.assign(giveback_30d=pd.Series(dtype=float))
    later = {(r.card_id, r.date): r.clean_price for r in daily[["card_id", "date", "clean_price"]].itertuples()}
    gb = []
    for r in spikes.itertuples():
        j = r.day_index + HORIZON
        p = later.get((r.card_id, dates[j])) if j < len(dates) else None
        rise = r.spike_price - r.baseline
        gb.append(np.nan if p is None or p != p or rise <= 0 else float(np.clip((r.spike_price - p) / rise, -1, 2)))
    return spikes.assign(giveback_30d=np.round(gb, 3))


def summarize(spikes, truth=None):
    out = {"horizon_days": HORIZON, "by_label": {}, "spikes_total": int(len(spikes))}
    done = spikes.dropna(subset=["giveback_30d"]) if len(spikes) else spikes
    for label in ["manufactured", "organic", "unclear"]:
        part = done[done["label"] == label] if len(done) else done
        out["by_label"][label] = {
            "labelled": int((spikes["label"] == label).sum()) if len(spikes) else 0,
            "with_outcome": int(len(part)),
            "median_giveback": None if part.empty else round(float(part["giveback_30d"].median()), 2),
            "share_gave_back_half": None if part.empty else round(float((part["giveback_30d"] >= 0.5).mean()), 2),
        }
    if truth is not None and len(truth) and len(spikes):
        t = truth.assign(manip=truth["kind"] != "organic")
        m = spikes.merge(t[["card_id", "day_index", "kind", "manip"]], on="card_id", how="left", suffixes=("", "_t"))
        m["hit"] = (m["day_index"] - m["day_index_t"]).between(-2, 12)
        m["true_manip"] = m["hit"] & m["manip"].fillna(False).astype(bool)
        m["true_org"] = m["hit"] & (m["kind"] == "organic")
        flagged = m[m["label"] == "manufactured"]
        caught = m[m["true_manip"] & (m["label"] == "manufactured")]["card_id"].nunique()
        seen = m[m["true_manip"]]["card_id"].nunique()
        out["vs_ground_truth"] = {
            "note": "simulation only; the simulator and detector share assumptions",
            "injected_manipulation_events": int(t["manip"].sum()),
            "surfaced_as_spikes": int(seen),
            "flags": int(len(flagged)),
            "precision": round(float(flagged["true_manip"].mean()), 3) if len(flagged) else None,
            "recall": round(caught / max(int(t["manip"].sum()), 1), 3),
            "real_demand_wrongly_flagged": int(flagged["true_org"].sum()),
            "by_kind": {k: {"events": int((t["kind"] == k).sum()),
                            "flagged_manufactured": int(m[(m["kind"] == k) & m["hit"] & (m["label"] == "manufactured")]["card_id"].nunique()),
                            "labelled_organic": int(m[(m["kind"] == k) & m["hit"] & (m["label"] == "organic")]["card_id"].nunique())}
                        for k in sorted(t["kind"].unique())},
        }
    return out
