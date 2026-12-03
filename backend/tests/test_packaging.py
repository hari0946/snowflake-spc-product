"""Static checks of the packaging files (no Docker, no Snowflake)."""
import json
import re
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.errors import register_error_handlers
from app.main import mount_static

ROOT = Path(__file__).resolve().parents[2]
APP_TABLES = ["DIM_PARAMETER", "CTRL_CHART_CONFIG", "CTRL_LIMITS", "CTRL_SIGNAL", "CTRL_CHART_RULE", "CTRL_EXCLUSION",
              "FACT_EVENT", "DIM_DEFECT_CLASS", "INSPECTION_DEFECT_COUNT", "AUDIT_LOG", "CTRL_REACTION_PLAN", "CTRL_CHART_NOTICE", "CTRL_LIMIT_REVISION", "MSA_STUDY", "FACT_MSA_READING", "APP_CONFIG", "UPLOADED_READINGS"]


def test_static_is_mounted_last_and_api_keeps_priority(tmp_path):
    (tmp_path / "index.html").write_text("<html>ui</html>")
    a = FastAPI()
    register_error_handlers(a)

    @a.get("/health")
    async def health():
        return {"status": "ok"}

    assert mount_static(a, tmp_path) is True
    c = TestClient(a)
    assert c.get("/").text == "<html>ui</html>"
    assert c.get("/health").json() == {"status": "ok"}
    r = c.get("/api/v1/nope")
    assert r.status_code == 404 and r.json()["code"] == "NOT_FOUND"


def test_static_skipped_when_folder_missing(tmp_path):
    assert mount_static(FastAPI(), tmp_path / "missing") is False


def test_manifest():
    m = yaml.safe_load((ROOT / "app" / "manifest.yml").read_text())
    assert m["manifest_version"] == 2
    assert m["artifacts"]["setup_script"] == "setup_script.sql" and m["artifacts"]["readme"] == "README.md"
    assert (ROOT / "app" / "README.md").is_file()
    assert m["artifacts"]["container_services"]["images"] == ["/spc_pkg/napp/img_repo/spc_app"]
    assert [list(p)[0] for p in m["privileges"]] == ["CREATE COMPUTE POOL", "BIND SERVICE ENDPOINT"]
    refs = {list(r)[0]: list(r.values())[0] for r in m["references"]}
    assert set(refs) == {"READINGS", "INSPECTIONS"}
    assert all(r["object_type"] == "TABLE" and r["privileges"] == ["SELECT"] for r in refs.values())
    assert refs["READINGS"]["required_at_setup"] is False and refs["INSPECTIONS"]["required_at_setup"] is False  # uploads also feed V_MEASUREMENT
    assert {r["register_callback"] for r in refs.values()} == {"core.register_reference"}


def test_service_spec():
    text = (ROOT / "app" / "services" / "spc_service.yaml").read_text()
    spec = yaml.safe_load(text)["spec"]
    c = spec["containers"][0]
    assert c["image"].startswith("/spc_pkg/napp/img_repo/spc_app")
    assert c["readinessProbe"] == {"port": 8000, "path": "/health"}
    assert spec["endpoints"] == [{"name": "ui", "port": 8000, "public": True}]
    cfg = json.loads(c["env"]["APP_CONFIG"].replace("{{ warehouse_name }}", "WH"))
    assert cfg == {"warehouse": "WH", "MAX_ROWS": 200000}
    assert "TODO" in text and "GOOD_QUALITY_CODES" in text   # still missing on purpose, and marked


def test_setup_script_sections():
    sql = (ROOT / "app" / "setup_script.sql").read_text()
    assert "CREATE OR REPLACE PROCEDURE CORE.REGISTER_REFERENCE(ref_name STRING, operation STRING, ref_or_alias STRING)" in sql
    for fn in ("SYSTEM$SET_REFERENCE", "SYSTEM$REMOVE_REFERENCE", "SYSTEM$REMOVE_ALL_REFERENCES"):
        assert fn in sql
    # V_MEASUREMENT exists from install (uploaded rows only, no reference); the callback widens it with READINGS
    install_part, callback_part = sql.split("CREATE OR REPLACE PROCEDURE CORE.REGISTER_REFERENCE")
    assert "CREATE OR REPLACE VIEW CORE.V_MEASUREMENT" in install_part and "reference(" not in install_part
    assert "FROM CORE.UPLOADED_READINGS s" in install_part
    assert callback_part.count("reference(''READINGS'')") == 1 and "UNION ALL" in callback_part
    assert "DROP VIEW IF EXISTS CORE.V_MEASUREMENT" not in sql      # removal falls back to the uploaded-only view
    assert callback_part.count("CREATE OR REPLACE VIEW CORE.V_MEASUREMENT") == 3   # ADD, REMOVE, CLEAR
    assert "CREATE COMPUTE POOL IF NOT EXISTS" in sql and "CREATE SERVICE IF NOT EXISTS CORE.SPC_SERVICE" in sql
    assert "QUERY_WAREHOUSE" in sql and "GRANT SERVICE ROLE CORE.SPC_SERVICE!ALL_ENDPOINTS_USAGE" in sql
    for t in APP_TABLES:
        grant = "GRANT SELECT, INSERT ON TABLE" if t == "AUDIT_LOG" else "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE"      # the audit log is append-only
        assert f"{grant} CORE.{t} TO APPLICATION ROLE app_public" in sql
        assert re.search(rf"CREATE TABLE IF NOT EXISTS CORE\.{t}\b", sql)


def test_dockerfile_and_ignore():
    d = (ROOT / "Dockerfile").read_text()
    assert "FROM python:3.11-slim" in d and "EXPOSE 8000" in d and "USER appuser" in d
    assert "uvicorn" in d and "STATIC_DIR=/srv/static" in d
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert ".env" in ignore
