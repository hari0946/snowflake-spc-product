"""Quality gates for item [148] Pareto analysis."""
import numpy as np

from app.spc.inference import pareto_analysis as pa

C = {"Scratches": 45, "Dents": 25, "Burrs": 15, "Paint": 10, "Other": 5}


def test_148_1():
    r = pa(C)
    rows = r["rows"]
    assert [x["pct"] for x in rows] == [45, 25, 15, 10, 5] and [round(x["cum_pct"], 9) for x in rows] == [45, 70, 85, 95, 100]
    assert r["vital_few"] == ["Scratches", "Dents", "Burrs"] and r["total"] == 100


def test_148_2():
    r = pa({"b": 10, "a": 10, "c": 30})
    assert [x["category"] for x in r["rows"]] == ["c", "a", "b"]                       # descending, ties by name ascending


def test_148_3():
    rng = np.random.default_rng(1483)
    for _ in range(100):
        d = {f"c{i}": float(v) for i, v in enumerate(rng.integers(1, 50, 12))}
        r = pa(d, top=20)
        cum = [x["cum_pct"] for x in r["rows"]]
        assert all(b >= a for a, b in zip(cum, cum[1:])) and cum[-1] == 100.0


def test_148_4():
    d = {f"c{i:02d}": float(30 - i) for i in range(15)}
    r = pa(d, top=10)
    assert len(r["rows"]) == 11 and r["rows"][-1]["category"] == "Other" and r["rows"][-1]["is_other"] is True
    assert abs(sum(x["value"] for x in r["rows"]) - sum(d.values())) <= 1e-9 and r["total"] == sum(d.values())


def test_148_5():
    rng = np.random.default_rng(1485)
    for _ in range(100):
        d = {f"c{i}": float(v) for i, v in enumerate(rng.integers(1, 99, int(rng.integers(2, 20))))}
        assert abs(sum(x["pct"] for x in pa(d)["rows"]) - 100) <= 1e-9
