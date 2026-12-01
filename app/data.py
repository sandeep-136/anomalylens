"""Synthetic fictional series with injected, labeled anomalies.

Every series is generated from a seed: trend + daily seasonality + noise,
then three kinds of anomalies are injected (spike, drop, level shift).
Labels say exactly which points were altered, so detectors can be scored.
Nothing here is real operational data.
"""
import numpy as np

SCENARIOS = {
    "latency": {"name": "API latency (ms)", "base": 120.0, "season": 25.0, "noise": 6.0, "trend": 0.02},
    "orders": {"name": "Orders per hour", "base": 300.0, "season": 140.0, "noise": 18.0, "trend": 0.05},
    "temp": {"name": "Sensor temperature (C)", "base": 40.0, "season": 4.0, "noise": 0.6, "trend": 0.0},
}
PERIOD = 24
LENGTH = 24 * 10


def generate(scenario="latency", seed=1, n=LENGTH, n_events=6):
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    season = cfg["season"] * np.sin(2 * np.pi * (t % PERIOD) / PERIOD - 1.2)
    y = cfg["base"] + cfg["trend"] * t + season + rng.normal(0, cfg["noise"], n)
    labels = np.zeros(n, dtype=int)
    events = []
    starts = rng.choice(np.arange(PERIOD * 2, n - 12), size=n_events * 3, replace=False)
    starts = sorted(starts)
    used = []
    for s in starts:
        if all(abs(s - u) > 14 for u in used):
            used.append(int(s))
        if len(used) == n_events:
            break
    kinds = ["spike", "drop", "shift"]
    for i, s in enumerate(used):
        kind = kinds[i % 3]
        mag = cfg["noise"] * rng.uniform(4, 8)
        if kind == "spike":
            length, delta = 1, mag
        elif kind == "drop":
            length, delta = 2, -mag
        else:
            length, delta = 6, mag * 0.8
        y[s:s + length] += delta
        labels[s:s + length] = 1
        events.append({"kind": kind, "start": s, "length": length})
    return {"values": [round(float(v), 3) for v in y], "labels": labels.tolist(),
            "events": events, "period": PERIOD, "scenario": scenario,
            "name": cfg["name"], "seed": seed}
