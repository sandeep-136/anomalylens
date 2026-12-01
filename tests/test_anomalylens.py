import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import data, detect, evaluate
from app.main import app

client = TestClient(app)


def test_generation_is_deterministic_and_labeled():
    a = data.generate("latency", 3)
    b = data.generate("latency", 3)
    assert a["values"] == b["values"]
    assert sum(a["labels"]) == sum(e["length"] for e in a["events"])
    assert len(a["events"]) == 6 and len(a["values"]) == data.LENGTH


def test_different_seeds_differ():
    assert data.generate("orders", 1)["values"] != data.generate("orders", 2)["values"]


def test_flat_noise_series_flags_few_points():
    rng = np.random.default_rng(0)
    out = detect.detect(rng.normal(0, 1, 240).tolist(), "seasonal", 24, 5.0)
    assert out["n_flagged"] <= 3


def test_obvious_spike_is_found_by_seasonal():
    d = data.generate("temp", 5)
    v = list(d["values"])
    i = 100
    v[i] += 40
    out = detect.detect(v, "seasonal", 24)
    assert out["flags"][i] == 1


def test_all_methods_return_aligned_scores():
    d = data.generate("latency", 2)
    for m in detect.METHODS:
        out = detect.detect(d["values"], m, d["period"])
        assert len(out["scores"]) == len(out["flags"]) == len(d["values"])


def test_too_short_input_rejected():
    with pytest.raises(ValueError):
        detect.detect([1.0] * 10, "seasonal")


def test_constant_series_does_not_crash():
    out = detect.detect([5.0] * 100, "seasonal", 24)
    assert out["n_flagged"] == 0


def test_point_metrics_arithmetic():
    m = evaluate.point_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_event_recall_tolerance():
    flags = [0] * 20
    flags[11] = 1
    found, total = evaluate.event_recall(flags, [{"start": 8, "length": 1}, {"start": 15, "length": 1}])
    assert (found, total) == (0, 2)  # 11 is 3 away from 8 (>2) and 4 from 15
    found, _ = evaluate.event_recall(flags, [{"start": 10, "length": 1}])
    assert found == 1


def test_false_alarm_runs_counted():
    flags = [0, 1, 1, 0, 0, 0, 0, 0, 0, 1]
    labels = [0] * 10
    assert evaluate.false_alarm_events(flags, labels) == 2


def test_seasonal_beats_rolling_on_benchmark():
    r = evaluate.run(range(1, 4))["methods"]
    assert r["seasonal"]["f1"] > r["rolling"]["f1"]
    assert r["seasonal"]["event_recall"] >= 0.9


def test_api_endpoints():
    assert client.get("/api/health").json()["ok"] is True
    s = client.get("/api/series?scenario=orders&seed=4").json()
    r = client.post("/api/detect", json={"values": s["values"], "method": "iforest", "period": 24})
    assert r.status_code == 200 and r.json()["n_flagged"] > 0
    assert client.get("/api/series?scenario=nope").status_code == 400
    assert client.post("/api/detect", json={"values": [1, 2, 3], "method": "seasonal"}).status_code == 400
    assert client.post("/api/detect", json={"values": [1.0] * 50, "method": "x"}).status_code == 400
    assert client.post("/api/parse", json={"text": "1,2"}).status_code == 400
    p = client.post("/api/parse", json={"text": ", ".join(str(i % 7) for i in range(60))})
    assert len(p.json()["values"]) == 60


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "A project by Sandeep Sagar" in r.text
