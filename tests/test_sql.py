"""Run sql/queries.sql against a real, throw-away PostgreSQL loaded with tests/sql/fixture.sql.

PostgreSQL comes from the ``pgserver`` package (bundled binaries, no system install).
The test module is skipped if pgserver or psycopg2 is not installed.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal
from pathlib import Path
from typing import Dict

import pytest

pgserver = pytest.importorskip("pgserver")
psycopg2 = pytest.importorskip("psycopg2")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "sql" / "schema.sql"
QUERIES = ROOT / "sql" / "queries.sql"
FIXTURE = ROOT / "tests" / "sql" / "fixture.sql"


def load_named_queries(path: Path) -> Dict[str, str]:
    """Split queries.sql into {name: sql} using the ``-- name: <id>`` markers."""
    parts = re.split(r"^-- name:\s*(\S+)\s*$", path.read_text(encoding="utf-8"), flags=re.M)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}


@pytest.fixture(scope="module")
def cursor(tmp_path_factory):
    server = pgserver.get_server(tmp_path_factory.mktemp("pgdata"), cleanup_mode="stop")
    conn = psycopg2.connect(server.get_uri())
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("DROP SCHEMA IF EXISTS clinical CASCADE; CREATE SCHEMA clinical; SET search_path TO clinical;")
    cur.execute(SCHEMA.read_text(encoding="utf-8"))
    cur.execute(FIXTURE.read_text(encoding="utf-8"))
    yield cur
    cur.execute("DROP SCHEMA clinical CASCADE;")
    conn.close()


@pytest.fixture(scope="module")
def queries():
    q = load_named_queries(QUERIES)
    assert len(q) == 5, f"expected 5 named queries, found {sorted(q)}"
    return q


def run(cursor, sql):
    cursor.execute(sql)
    return cursor.fetchall()


def test_q1_counts_distinct_patients_in_2025_only(cursor, queries):
    # p1 (two visits, counted once), p3 (31 Dec 2025), p5 ('neurology '), p7.
    # Excluded: p2 (31 Dec 2024), p4 (1 Jan 2026).
    assert run(cursor, queries["q1_neurology_patients_2025"]) == [(4,)]


def test_q2_first_visit_keeps_all_patients_and_breaks_ties(cursor, queries):
    rows = run(cursor, queries["q2_first_visit_per_patient"])
    got = {r[0]: (r[1], r[2], r[3]) for r in rows}
    assert len(rows) == 7                                     # one row per patient
    assert got[1] == (1, dt.date(2025, 3, 1), "Neurology")
    assert got[2] == (3, dt.date(2024, 12, 31), "Neurology")
    assert got[3] == (8, dt.date(2023, 1, 10), "Cardiology")  # tie -> lower visit_id
    assert got[6] == (None, None, None)                       # patient without visits


def test_q3_parkinsons_never_on_levodopa(cursor, queries):
    # p1: levodopa via patient_id -> excluded; p4: levodopa row with NULL patient_id,
    # resolved through its visit -> excluded; p7: levodopa -> excluded;
    # p5: G21.0 is not G20 -> not a candidate. p2 has 'G20.A1' (sub-code) -> included.
    assert run(cursor, queries["q3_parkinsons_without_levodopa"]) == [(2,), (3,)]


def test_q4_average_includes_visits_without_diagnoses(cursor, queries):
    rows = run(cursor, queries["q4_avg_diagnoses_per_visit_2025"])
    got = {r[0]: (r[1], r[2], r[3]) for r in rows}
    # Neurology 2025 visits: 1(2 dx), 2(0), 4(1), 6(1), 10(1), 11(0) -> 5 / 6 = 0.83
    # (an INNER JOIN would give 5 / 4 = 1.25).
    assert got["neurology"] == (6, 5, Decimal("0.83"))
    assert got["oncology"] == (1, 2, Decimal("2.00"))
    assert set(got) == {"neurology", "oncology"}


def test_q5_exactly_one_latest_note_per_visit(cursor, queries):
    rows = run(cursor, queries["q5_latest_note_per_visit"])
    got = {r[0]: r[1] for r in rows}
    assert len(rows) == len(got)                              # no duplicate visits
    assert got == {1: 2, 2: 3, 4: 5, 6: 7, 7: 8}
