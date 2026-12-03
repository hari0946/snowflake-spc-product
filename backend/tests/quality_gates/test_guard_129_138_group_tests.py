"""Guardrails items 129-138: t-tests, F, Levene, Bartlett, ANOVA, Tukey, Kruskal-Wallis. Names: test_g<item>_<k>."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc import inference as inf
from tests import fakes
from tests.fakes import FakeRepo

RNG = np.random.default_rng(29)
W1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T01:00:00Z"}
W2 = {"from": "2026-01-01T01:00:00Z", "to": "2026-01-01T02:00:00Z"}
WALL = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
A = RNG.normal(10, 1, 60)
B = RNG.normal(10.5, 1, 60)
AB = list(A) + list(B)


def post(path, body=None, raw=None):
    with TestClient(app) as c:
        if raw is not None:
            return c.post("/api/v1/analysis" + path, content=raw, headers={"content-type": "application/json"})
        return c.post("/api/v1/analysis" + path, json=body)


def setup(monkeypatch, values):
    f = FakeRepo(monkeypatch, values=list(values))
    f.parameter_overrides = {"TARGET": 10.0}
    return f


def machines(monkeypatch, labels):
    orig = fakes.measurements_frame

    def mf(values, **kw):
        df = orig(values, **kw)
        df["MACHINE_ID"] = [labels[i % len(labels)] if callable(labels) is False else labels(i) for i in range(len(df))]
        return df
    monkeypatch.setattr(fakes, "measurements_frame", mf)


def two(body=None, path="/t-test/two-sample"):
    return post(path, {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}, **(body or {})})


def grouped(path, body=None):
    return post(path, {"param_id": 1, "group_by": "machine", "window": WALL, **(body or {})})


# ---------------------------------------------------------------- 129 one-sample t
def test_g129_1():
    same = inf.one_sample_t_test([5.0] * 6, 5.0)
    assert same["p_value"] == 1.0 and same["note"] == "no difference"
    diff = inf.one_sample_t_test([5.0] * 6, 6.0)
    assert diff["p_value"] is None and diff["note"] == "all readings identical and different from target"


def test_g129_2(monkeypatch):
    setup(monkeypatch, [10.0])
    assert post("/t-test/one-sample", {"param_id": 1, "window": WALL}).status_code == 422
    with pytest.raises(InsufficientData):
        inf.one_sample_t_test([1.0], 1.0)


def test_g129_3(monkeypatch):
    setup(monkeypatch, list(np.arange(40) * 0.2 + RNG.normal(0, 0.1, 40)))
    d = post("/t-test/one-sample", {"param_id": 1, "window": WALL, "mu0": 3.0}).json()["data"]
    assert "AUTOCORRELATED_P_VALUE_TOO_SMALL" in d["warnings"]


def test_g129_4(monkeypatch):
    setup(monkeypatch, list(RNG.lognormal(0, 1.2, 20)))
    d = post("/t-test/one-sample", {"param_id": 1, "window": WALL, "mu0": 1.0}).json()["data"]
    assert any("NON_NORMAL" in w for w in d["warnings"])


def test_g129_5(monkeypatch):
    f = setup(monkeypatch, list(A))
    base = '{"param_id": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}, "mu0": %s}'
    for bad in ("NaN", '"abc"', "Infinity", "null"):
        r = post("/t-test/one-sample", raw=base % bad)
        if bad == "null":
            continue                                                # null falls back to the parameter TARGET
        assert r.status_code == 400, (bad, r.text)
    f.parameter_overrides = {"TARGET": None}
    r = post("/t-test/one-sample", {"param_id": 1, "window": WALL})
    assert r.status_code == 400 and r.json()["code"] == "TARGET_REQUIRED"


def test_g129_6(monkeypatch):
    setup(monkeypatch, list(A))
    for alt in ("both", "two_sided", "", "GREATER"):
        assert post("/t-test/one-sample", {"param_id": 1, "window": WALL, "mu0": 10, "alternative": alt}).status_code == 400
    with pytest.raises(ValueError):
        inf.one_sample_t_test(A, 10, "both")


# ---------------------------------------------------------------- 130 pooled
def test_g130_1(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.two_sample_t_test([1.0], [1.0, 2.0], True)
    r = inf.two_sample_t_test([2.0, 2.0, 2.0], [2.0, 2.0, 2.0], True)
    assert r["p_value"] == 1.0 and "ZERO_VARIANCE_BOTH_GROUPS" in r["warnings"]
    r2 = inf.two_sample_t_test([2.0, 2.0, 2.0], [3.0, 3.0, 3.0], True)
    assert r2["p_value"] is None and r2["diff"] == -1.0
    setup(monkeypatch, [1.0])
    assert two({"equal_var": True}).status_code == 422


def test_g130_2(monkeypatch):
    setup(monkeypatch, AB)
    r = post("/t-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W1}, "equal_var": True})
    assert r.status_code == 400 and r.json()["code"] == "OVERLAPPING_GROUPS"
    r = post("/t-test/two-sample", {"param_id": 1, "group_a": {"window": WALL}, "group_b": {"window": W2}})
    assert r.status_code == 400 and r.json()["code"] == "OVERLAPPING_GROUPS"


def test_g130_3(monkeypatch):
    a = RNG.normal(10, 1, 20)
    b = RNG.normal(10, 6, 80)
    r = inf.two_sample_t_test(a, b, True)
    assert "POOLED_UNRELIABLE_UNEQUAL_VARIANCES_OR_SIZES" in r["warnings"]
    assert r["welch_promoted"] is True and r["welch"]["df"] == pytest.approx(inf.welch_t_test(a, b)["df"])
    ok = inf.two_sample_t_test(RNG.normal(10, 1, 30), RNG.normal(10, 1, 30), True)
    assert ok["welch_promoted"] is False


def test_g130_4(monkeypatch):
    setup(monkeypatch, AB)
    assert two().json()["data"]["method"] == "welch"
    assert two({"equal_var": True}).json()["data"]["method"] == "pooled"
    assert two({"equal_var": "maybe"}).status_code == 400
    assert inf.two_sample_t_test([1, 2, 3], [2, 3, 5])["method"] == "welch"


def test_g130_5(monkeypatch):
    setup(monkeypatch, [float("nan")] * 2 + list(A[:58]) + list(B))
    r = two()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        inf.two_sample_t_test([1.0, float("nan"), 2.0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------- 131 Welch
def test_g131_1():
    r = inf.welch_t_test([3.0, 3.0, 3.0], [4.0, 4.0, 4.0])
    assert r["p_value"] is None and r["diff"] == -1.0 and r["t"] is None


def test_g131_2():
    a, b = [5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0, 9.0]
    assert inf.welch_t_test(a, b)["df"] == 5.0                       # n_b - 1
    assert inf.welch_t_test(b, a)["df"] == 5.0


def test_g131_3(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.welch_t_test([1.0], [1.0, 2.0])
    setup(monkeypatch, [1.0])
    assert two().status_code == 422


def test_g131_4(monkeypatch):
    setup(monkeypatch, list(RNG.lognormal(0, 1.5, 12)) + list(RNG.lognormal(0.3, 1.5, 12)))
    w1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:12:00Z"}
    w2 = {"from": "2026-01-01T00:12:00Z", "to": "2026-01-01T00:24:00Z"}
    d = post("/t-test/two-sample", {"param_id": 1, "group_a": {"window": w1}, "group_b": {"window": w2}}).json()["data"]
    assert any("MANN_WHITNEY" in w for w in d["warnings"])


def test_g131_5(monkeypatch):
    setup(monkeypatch, AB)
    assert post("/t-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": WALL}}).status_code == 400


def test_g131_6(monkeypatch):
    setup(monkeypatch, [float("nan"), float("inf")] + list(A[:58]) + list(B))
    r = two()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n1"] == 58
    with pytest.raises(ValueError):
        inf.welch_t_test([1.0, float("inf"), 2.0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------- 132 paired
def test_g132_1():
    r = inf.paired_t_test([5.0, 6.0, 7.0], [4.0, 5.0, 6.0])
    assert r["p_value"] is None and r["mean_diff"] == 1.0 and "same amount" in r["note"]


def test_g132_2(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.paired_t_test([1.0], [2.0])
    with pytest.raises(InsufficientData):
        inf.paired_t_test([1.0, float("nan")], [2.0, 3.0])
    setup(monkeypatch, [1.0, 2.0] + [3.0] * 0)
    w1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:01:00Z"}
    w2 = {"from": "2026-01-01T00:01:00Z", "to": "2026-01-01T00:02:00Z"}
    assert post("/t-test/paired", {"param_id": 1, "condition_a": {"window": w1}, "condition_b": {"window": w2}}).status_code == 422


def test_g132_3(monkeypatch):
    setup(monkeypatch, AB)
    w1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:50:00Z"}
    r = post("/t-test/paired", {"param_id": 1, "condition_a": {"window": w1}, "condition_b": {"window": W2}})
    assert r.status_code == 400 and r.json()["code"] == "PAIRING_KEY_REQUIRED"
    ok = post("/t-test/paired", {"param_id": 1, "condition_a": {"window": W1}, "condition_b": {"window": W2},
                                  "pairs": [{"a_measurement_id": 1000 + i, "b_measurement_id": 1060 + (59 - i)} for i in range(60)]})
    assert ok.status_code == 200 and ok.json()["data"]["n_pairs"] == 60 and ok.json()["data"]["pairing"] == "explicit"
    assert ok.json()["data"]["mean_diff"] == pytest.approx(float(np.mean(A - B[::-1])))
    assert post("/t-test/paired", {"param_id": 1, "condition_a": {"window": W1}, "condition_b": {"window": W2}, "pairs": []}).status_code == 400


def test_g132_4(monkeypatch):
    setup(monkeypatch, AB)
    pairs = [{"a_measurement_id": 1000 + i, "b_measurement_id": 1060 + i} for i in range(58)] + [
        {"a_measurement_id": 1058, "b_measurement_id": 99999}, {"a_measurement_id": 77777, "b_measurement_id": 1119}]
    r = post("/t-test/paired", {"param_id": 1, "condition_a": {"window": W1}, "condition_b": {"window": W2}, "pairs": pairs})
    d = r.json()["data"]
    assert r.status_code == 200 and d["n_pairs"] == 58 and d["n_pairs_dropped"] == 2
    assert inf.paired_t_test([1, 2, None, 4], [2, 3, 4, None])["n_pairs_dropped"] == 2


def test_g132_5(monkeypatch):
    setup(monkeypatch, [1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.1, 0.9, 1.0, 1.0, 40.0] + [1.0] * 12)
    w1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:12:00Z"}
    w2 = {"from": "2026-01-01T00:12:00Z", "to": "2026-01-01T00:24:00Z"}
    d = post("/t-test/paired", {"param_id": 1, "condition_a": {"window": w1}, "condition_b": {"window": w2}}).json()["data"]
    assert any("WILCOXON" in w for w in d["warnings"])


# ---------------------------------------------------------------- 133 F-test
def test_g133_1():
    r = inf.f_test_for_two_variances([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    assert r["f"] is None and r["p_value"] is None and r["note"] == "one group has no variation"


def test_g133_2(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.f_test_for_two_variances([1.0], [1.0, 2.0])
    setup(monkeypatch, [1.0])
    assert two(path="/variance-test/two-sample").status_code == 422


def test_g133_3(monkeypatch):
    setup(monkeypatch, list(RNG.lognormal(0, 1.2, 60)) + list(RNG.lognormal(0, 1.2, 60)))
    d = two(path="/variance-test/two-sample").json()["data"]
    assert d["normality_warning"] is True and d["highlight_levene"] is True and d["levene_p"] is not None
    setup(monkeypatch, AB)
    assert two(path="/variance-test/two-sample").json()["data"]["highlight_levene"] is False


def test_g133_4(monkeypatch):
    setup(monkeypatch, AB)
    d = two(path="/variance-test/two-sample").json()["data"]
    assert "pooled" in d["gate_note"] and "only" in d["gate_note"]


def test_g133_5(monkeypatch):
    setup(monkeypatch, [float("nan"), float("inf")] + list(A[:58]) + list(B))
    r = two(path="/variance-test/two-sample")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        inf.f_test_for_two_variances([1.0, float("nan"), 2.0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------- 134 Levene
def test_g134_1():
    r = inf.levene_s_test({"a": [1, 2, 3, 4], "b": [2, 3, 4, 6], "c": [9, 9]})
    assert r["excluded"] == ["c"] and r["k"] == 2


def test_g134_2():
    r = inf.levene_s_test({"a": [1.0, 1.0, 1.0, 1.0], "b": [5.0, 5.0, 5.0, 5.0]})
    assert r["w"] is None and r["p_value"] is None


def test_g134_3():
    r = inf.levene_s_test({"a": [1, 2, 3, 4.5], "b": [2, 3, 4, 6.5]})
    assert "conservative" in r["note"]
    big = inf.levene_s_test({"a": list(RNG.normal(0, 1, 10)), "b": list(RNG.normal(0, 1, 10))})
    assert big["note"] is None


def test_g134_4(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.levene_s_test({"a": [1, 2, 3, 4]})
    with pytest.raises(InsufficientData):
        inf.levene_s_test({"a": [1, 2, 3, 4], "b": [1, 2]})
    setup(monkeypatch, A)
    assert grouped("/variance-test/levene").status_code == 422                      # one machine


def test_g134_5(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    machines(monkeypatch, ["A", "B"])
    r = grouped("/variance-test/levene")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_total"] == 60
    with pytest.raises(ValueError):
        inf.levene_s_test({"a": [1, 2, float("nan")], "b": [1, 2, 3]})


# ---------------------------------------------------------------- 135 Bartlett
def test_g135_1():
    r = inf.bartlett_s_test({"a": [1, 2, 3], "b": [4.0, 4.0, 4.0]})
    assert r["valid"] is False and r["reason"] == "ZERO_VARIANCE_GROUP" and r["p_value"] is None and r["k"] == 2
    assert [g["key"] for g in r["groups"]] == ["a", "b"]                            # the group is never dropped silently


def test_g135_2():
    r = inf.bartlett_s_test({"a": [1, 2, 3], "b": [1, 3, 5], "c": [7]})
    assert r["excluded"] == ["c"] and r["k"] == 2
    with pytest.raises(InsufficientData):
        inf.bartlett_s_test({"a": [1, 2, 3], "b": [7]})


def test_g135_3(monkeypatch):
    setup(monkeypatch, list(RNG.lognormal(0, 1.3, 80)))
    machines(monkeypatch, ["A", "B"])
    d = grouped("/variance-test/bartlett").json()["data"]
    assert d["normality_warning"] is True


def test_g135_4():
    import inspect
    r = inf.bartlett_s_test({"a": [0.0, 0.0, 0.0], "b": [1, 2, 3]})
    assert r["valid"] is False and r["chi2"] is None
    assert "np.any(vs == 0)" in inspect.getsource(inf.bartlett_s_test)


def test_g135_5(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    machines(monkeypatch, ["A", "B"])
    r = grouped("/variance-test/bartlett")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        inf.bartlett_s_test({"a": [1, 2, float("inf")], "b": [1, 2, 3]})


# ---------------------------------------------------------------- 136 ANOVA
def test_g136_1():
    r = inf.one_way_anova({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [20.0]})
    assert "GROUP_WITH_ONE_READING" in r["warnings"] and r["df_within"] == 4 and r["ssb"] > 0
    g = [x for x in r["groups"] if x["key"] == "c"][0]
    assert g["n"] == 1 and g["s"] is None


def test_g136_2():
    r = inf.one_way_anova({"a": [1.0, 1.0], "b": [2.0, 2.0]})
    assert r["f"] is None and r["p_value"] is None and r["msw"] == 0


def test_g136_3(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.one_way_anova({"a": [1, 2, 3]})
    with pytest.raises(InsufficientData):
        inf.one_way_anova({"a": [1], "b": [2]})
    setup(monkeypatch, A)
    assert grouped("/anova/one-way").status_code == 422


def test_g136_4():
    r = inf.one_way_anova({"a": list(RNG.normal(10, 0.2, 30)), "b": list(RNG.normal(10, 6, 30)), "c": list(RNG.normal(11, 0.3, 30))})
    assert r["welch_promoted"] is True and r["welch"] is not None


def test_g136_5(monkeypatch):
    setup(monkeypatch, list(np.arange(120) * 0.1))
    machines(monkeypatch, ["A", "B", "C"])
    d = post("/anova/one-way", {"param_id": 1, "group_by": "day", "window": WALL}).json()
    assert d.get("code") == "INSUFFICIENT_DATA" or any("NOT_INDEPENDENT" in w for w in d["data"]["warnings"])
    f = setup(monkeypatch, list(np.arange(120) * 0.1))
    f.frame_override = fakes.measurements_frame(list(np.arange(120) * 0.1))
    f.frame_override["MEASURED_AT"] = [f.frame_override["MEASURED_AT"].iloc[0] + __import__("pandas").Timedelta(hours=12 * (i // 40)) for i in range(120)]
    r = post("/anova/one-way", {"param_id": 1, "group_by": "day", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"}})
    assert r.status_code == 200 and any("NOT_INDEPENDENT" in w for w in r.json()["data"]["warnings"])


def test_g136_6(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    machines(monkeypatch, ["A", "B"])
    r = grouped("/anova/one-way")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_total"] == 60
    with pytest.raises(ValueError):
        inf.one_way_anova({"a": [1, float("nan")], "b": [1, 2]})


# ---------------------------------------------------------------- 137 Tukey
def test_g137_1(monkeypatch):
    with pytest.raises(ValueError):
        inf.tukey_comparison({"a": [1, 2, 3], "b": [2, 3, 4]})
    setup(monkeypatch, A)
    machines(monkeypatch, ["A", "B"])
    r = grouped("/anova/tukey")
    assert r.status_code == 400


def test_g137_2():
    r = inf.tukey_comparison({"a": [1.0, 1.0], "b": [2.0, 2.0], "c": [3.0, 3.0]})
    assert r["valid"] is False and r["mse"] == 0 and r["pairs"] == []


def test_g137_3():
    r = inf.tukey_comparison({"a": list(RNG.normal(10, 0.2, 30)), "b": list(RNG.normal(10, 6, 30)), "c": list(RNG.normal(11, 0.3, 30))})
    assert r["games_howell_suggested"] is True and "Games-Howell" in r["note"]
    eq = inf.tukey_comparison({k: list(RNG.normal(10, 1, 30)) for k in "abc"})
    assert eq["games_howell_suggested"] is False


def test_g137_4():
    r = inf.tukey_comparison({k: list(RNG.normal(10, 1, 6)) for k in "abcde"})
    assert r["n_comparisons"] == 10 and r["max_groups"] == 50
    with pytest.raises(ValueError):
        inf.tukey_comparison({str(i): [1.0, 2.0, 3.0 + i] for i in range(51)})


def test_g137_5(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    machines(monkeypatch, ["A", "B", "C"])
    r = grouped("/anova/tukey")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        inf.tukey_comparison({"a": [1, 2, float("nan")], "b": [1, 2, 3], "c": [4, 5, 6]})


# ---------------------------------------------------------------- 138 Kruskal-Wallis
def test_g138_1():
    r = inf.kruskal_wallis({"a": [3.0, 3.0, 3.0], "b": [3.0, 3.0], "c": [3.0, 3.0, 3.0]})
    assert r["h"] is None and r["p_value"] is None and r["tie_correction"] <= 0


def test_g138_2(monkeypatch):
    r = inf.kruskal_wallis({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0]})
    assert r["p_method"] == "permutation" and r["seed"] == 12345
    setup(monkeypatch, list(A[:4]) + list(B[:4]))
    machines(monkeypatch, lambda i: "A" if i < 4 else "B")
    d = grouped("/kruskal-wallis")
    assert d.json()["data"]["p_method"] == "permutation" and d.json()["meta"]["seed"] == 12345


def test_g138_3(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.kruskal_wallis({"a": [1, 2, 3]})
    setup(monkeypatch, A)
    assert grouped("/kruskal-wallis").status_code == 422


def test_g138_4():
    import inspect
    r = inf.kruskal_wallis({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, n_perm=10 ** 9, max_seconds=0.2)
    assert r["permutations_run"] < 10 ** 9 and r["time_capped"] is True
    from app.services import inference as svc
    assert "run_auto" in inspect.getsource(svc.kruskal) or "heavy" in inspect.getsource(svc.kruskal)


def test_g138_5(monkeypatch):
    setup(monkeypatch, list(A[:30]) + list(B[:30]))
    machines(monkeypatch, lambda i: "ABC"[i % 3])
    d = grouped("/kruskal-wallis").json()["data"]
    assert "dunn" in d and d["dunn"]["adjustment"] in ("bonferroni", "holm") and all("p_adjusted" in p for p in d["dunn"]["pairs"])
    assert d["follow_up"] == "dunn"
    assert "mann_whitney" not in str(d).lower()


def test_g138_6(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    machines(monkeypatch, ["A", "B"])
    r = grouped("/kruskal-wallis")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_total"] == 60
    with pytest.raises(ValueError):
        inf.kruskal_wallis({"a": [1, 2, float("nan")], "b": [1, 2, 3]})
