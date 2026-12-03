"""Quality gates for item [210] Logic: Measurement system first."""
import json
from types import SimpleNamespace

import pandas as pd

from app.spc.logic import measurement_system_first as msf
from tests.test_logic_routes import msa_client

TODAY = pd.Timestamp("2026-11-24")


def test_210_1():
    tv = msf(5.84, 34.65, 24, basis="tv")
    assert tv["status"] == "acceptable" and tv["basis"] == "tv" and tv["pct_grr_tv"] == 5.84 and tv["pct_grr_tol"] == 34.65          # the badge shows both
    assert msf(5.84, 34.65, 24, basis="tolerance")["status"] == "unacceptable"
    assert msf(None, None, None)["status"] == "unknown"
    old = msf(5.84, 34.65, 24, pd.Timestamp("2025-09-24"), TODAY, 12)                                                                # 14 months ago, 12-month validity
    assert old["status"] == "expired" and old["expired"] is True


def test_210_2():
    s = lambda p: msf(p, None, 24)["status"]
    assert (s(9.99), s(10.0), s(30.0), s(30.01)) == ("acceptable", "conditional", "conditional", "unacceptable")


def _patch_grr(monkeypatch, by_id):
    import app.services.msa as msa_svc

    async def fake_grr(study_id, *a, **k):
        return SimpleNamespace(data=by_id[study_id])
    monkeypatch.setattr(msa_svc, "grr", fake_grr)


def test_210_3(monkeypatch):
    recent = (pd.Timestamp.now() - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    fake, c = msa_client(monkeypatch, study_date=recent)
    fake.msa_studies = [(5, 1, "GRR", recent, 3, 2, 2), (6, 1, "GRR", recent, 3, 2, 2), (7, 1, "GRR", recent, 3, 2, 2)]
    _patch_grr(monkeypatch, {5: {"pct_grr_tv": 5.0, "pct_grr_tol": 8.0, "ndc": 20}, 6: {"pct_grr_tv": 12.0, "pct_grr_tol": 20.0, "ndc": 12}, 7: {"pct_grr_tv": 35.0, "pct_grr_tol": 40.0, "ndc": 3}})
    with c:
        d = c.get("/api/v1/parameters/1/msa-status").json()["data"]
    assert d["status"] == "unacceptable" and d["study_id"] == 7 and sorted(s["study_id"] for s in d["studies"]) == [5, 6, 7]


def test_210_4(monkeypatch):
    fake, c = msa_client(monkeypatch, study_date=(pd.Timestamp.now() - pd.DateOffset(months=1)).strftime("%Y-%m-%d"))
    _patch_grr(monkeypatch, {5: {"pct_grr_tv": 5.84, "pct_grr_tol": 34.65, "ndc": 24}})
    with c:
        ctl = c.get("/api/v1/parameters/1/msa-status", params={"basis": "tv"}).json()["data"]
        acc = c.get("/api/v1/parameters/1/msa-status", params={"basis": "tolerance"}).json()["data"]
    assert ctl["status"] == "acceptable" and acc["status"] == "unacceptable"                                                      # control: % of total variation; acceptance: % of tolerance


def test_210_5(monkeypatch):
    fake, c = msa_client(monkeypatch, study_date=(pd.Timestamp.now() - pd.DateOffset(months=3)).strftime("%Y-%m-%d"))               # three months old
    _patch_grr(monkeypatch, {5: {"pct_grr_tv": 5.0, "pct_grr_tol": 8.0, "ndc": 20}})
    with c:
        base = c.get("/api/v1/parameters/1/msa-status").json()["data"]["status"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MSA_VALIDITY_MONTHS": 1}))
    with c:
        short = c.get("/api/v1/parameters/1/msa-status").json()["data"]["status"]
    assert short == "expired" and base != "expired"
