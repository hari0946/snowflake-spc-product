import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import load_dev_data as ld  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "scripts" / "sample_readings.csv"


def write(tmp_path, text):
    p = tmp_path / "r.csv"
    p.write_text(text)
    return p


def test_sample_csv_parses():
    df = ld.read_readings_csv(SAMPLE)
    assert len(df) == 49 and set(df["TAG"]) == {"SAMPLE_A", "SAMPLE_B", "SAMPLE_C", "SAMPLE_E"}
    a = df[df["TAG"] == "SAMPLE_A"]
    assert a["VALUE"].sum() == 135.0 and set(df["QUALITY"]) == {192}


def test_timestamps_become_naive_utc_and_blank_value_is_null(tmp_path):
    p = write(tmp_path, "machine_id, tag ,ts,value,quality\n"
                        "M1,T1,2026-01-01T05:30:00+05:30,1.5,192\n"
                        "M1,T1,2026-01-01 01:00:00,,192\n")
    df = ld.read_readings_csv(p)
    assert df["TS"].tolist() == [pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-01 01:00:00")]
    assert df["VALUE"].iloc[0] == 1.5 and pd.isna(df["VALUE"].iloc[1])


@pytest.mark.parametrize("text,fragment", [
    ("MACHINE_ID,TAG,TS,VALUE\nM1,T1,2026-01-01,1\n", "missing column"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\n", "no data rows"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\n,T1,2026-01-01,1,192\n", "MACHINE_ID is blank"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,not-a-date,1,192\n", "TS cannot be parsed"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01,abc,192\n", "VALUE is not a number"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01,1,1.5\n", "QUALITY must be an integer"),
    ("MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01,1,\n", "QUALITY must be an integer"),
])
def test_bad_csv_is_rejected_with_row_numbers(tmp_path, text, fragment):
    with pytest.raises(ld.LoadError) as e:
        ld.read_readings_csv(write(tmp_path, text))
    assert fragment in str(e.value)


def test_error_reports_spreadsheet_row_numbers(tmp_path):
    p = write(tmp_path, "MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01,1,192\nM1,T1,garbage,1,192\n")
    with pytest.raises(ld.LoadError, match=r"\[3\]"):
        ld.read_readings_csv(p)


@pytest.mark.parametrize("name,ok", [("dev", "DEV"), ("My_Test1", "MY_TEST1")])
def test_schema_names(name, ok):
    assert ld.validate_schema(name) == ok


@pytest.mark.parametrize("name", ["core", "PUBLIC", "information_schema", "a b", "x;drop", "1abc", ""])
def test_schema_names_rejected(name):
    with pytest.raises(ld.LoadError):
        ld.validate_schema(name)


def test_sql_comes_from_the_setup_script_with_the_schema_substituted():
    tables = ld.app_table_statements("DEV")
    assert len(tables) == 22 and all("CORE." not in t and t.startswith("CREATE TABLE IF NOT EXISTS DEV.") for t in tables)
    view = ld.measurement_view_statement("DEV")
    assert "reference(" not in view and "FROM DEV.READINGS" in view and "FROM DEV.UPLOADED_READINGS" in view
    assert "UNION ALL" in view and "DEV.DIM_PARAMETER" in view and "CORE." not in view
    assert view.startswith("CREATE OR REPLACE VIEW DEV.V_MEASUREMENT AS") and "HASH(s.MACHINE_ID, s.TAG, s.TS)" in view
    assert "NUMBER(18,6)" in ld.readings_table_statement("DEV")
