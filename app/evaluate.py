"""Score each detector against injected labels, averaged over several seeds."""
import numpy as np
from . import data, detect

TOLERANCE = 2          # an event counts as found if a flag lands within +/-2 points


def point_metrics(flags, labels):
    f, l = np.asarray(flags), np.asarray(labels)
    tp = int(((f == 1) & (l == 1)).sum())
    fp = int(((f == 1) & (l == 0)).sum())
    fn = int(((f == 0) & (l == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def event_recall(flags, events):
    f = np.asarray(flags)
    found = 0
    for e in events:
        lo = max(0, e["start"] - TOLERANCE)
        hi = min(len(f), e["start"] + e["length"] + TOLERANCE)
        if f[lo:hi].any():
            found += 1
    return found, len(events)


def false_alarm_events(flags, labels):
    """Count separate runs of flagged points that touch no labeled anomaly."""
    f, l = np.asarray(flags), np.asarray(labels)
    near = np.zeros(len(l), dtype=bool)
    for i in np.where(l == 1)[0]:
        near[max(0, i - TOLERANCE):i + TOLERANCE + 1] = True
    runs, i = 0, 0
    while i < len(f):
        if f[i]:
            j = i
            while j < len(f) and f[j]:
                j += 1
            if not near[i:j].any():
                runs += 1
            i = j
        else:
            i += 1
    return runs


def run(seeds=range(1, 11)):
    rows = {}
    for scen in data.SCENARIOS:
        for m in detect.METHODS:
            agg = {"tp": 0, "fp": 0, "fn": 0, "ev_found": 0, "ev_total": 0, "false_alarms": 0}
            for s in seeds:
                d = data.generate(scen, s)
                out = detect.detect(d["values"], m, d["period"])
                pm = point_metrics(out["flags"], d["labels"])
                found, total = event_recall(out["flags"], d["events"])
                agg["tp"] += pm["tp"]; agg["fp"] += pm["fp"]; agg["fn"] += pm["fn"]
                agg["ev_found"] += found; agg["ev_total"] += total
                agg["false_alarms"] += false_alarm_events(out["flags"], d["labels"])
            tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            agg.update({"precision": round(p, 3), "recall": round(r, 3),
                        "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                        "event_recall": round(agg["ev_found"] / agg["ev_total"], 3)})
            rows[f"{scen}|{m}"] = agg
    methods = {}
    for m in detect.METHODS:
        mine = [v for k, v in rows.items() if k.endswith("|" + m)]
        tp = sum(v["tp"] for v in mine); fp = sum(v["fp"] for v in mine); fn = sum(v["fn"] for v in mine)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        evf = sum(v["ev_found"] for v in mine); evt = sum(v["ev_total"] for v in mine)
        methods[m] = {"name": detect.METHODS[m], "precision": round(p, 3), "recall": round(r, 3),
                      "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                      "event_recall": round(evf / evt, 3),
                      "false_alarm_events": sum(v["false_alarms"] for v in mine)}
    return {"seeds": len(list(seeds)), "series_per_method": len(list(seeds)) * len(data.SCENARIOS),
            "methods": methods, "by_scenario": rows}


if __name__ == "__main__":
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.json")
    with open(path, "w") as fh:
        json.dump(run(), fh)
    print("wrote", path)
