"""The scheduled Clustox batch: rotating searches, the shortlist and the queue."""

import importlib.util
import json
import sqlite3
from types import SimpleNamespace

import pytest
import yaml

from sellbird.config import SellbirdConfig
from sellbird.paths import PROJECT_ROOT


@pytest.fixture
def cb(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("cb", PROJECT_ROOT / "scripts" / "clustox_batch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE companies (id TEXT, name TEXT, domain TEXT, source_url TEXT, industry TEXT,
                                notes TEXT DEFAULT '', prospects_checked_at TEXT, location TEXT);
        CREATE TABLE prospects (id TEXT, company_id TEXT);
        CREATE TABLE observations (company_id TEXT, signal_code TEXT, value_text TEXT, value_num REAL);
    """)
    con.commit()
    monkeypatch.setattr(mod, "DB", str(path))
    monkeypatch.setattr(mod, "CURSOR", tmp_path / "cursor.json")
    return mod


def _config():
    c = SellbirdConfig(**yaml.safe_load((PROJECT_ROOT / "sellbird.yaml").read_text(encoding="utf-8")))
    c.icp.industries = ["B2B SaaS", "FinTech"]
    c.icp.hiring_signals = ["Software Engineer", "React Developer"]
    return c


def _add(cb, cid, *obs, checked=None):
    with cb.db() as con:
        con.execute("INSERT INTO companies (id, name, domain, industry, prospects_checked_at) "
                    "VALUES (?,?,?,?,?)", (cid, cid, f"{cid}.test", "x", checked))
        for code, text, num in obs:
            con.execute("INSERT INTO observations VALUES (?,?,?,?)", (cid, code, text, num))
        con.commit()
    return {"id": cid, "domain": f"{cid}.test", "name": cid, "industry": "x"}


def test_the_pool_is_wide_repeatable_and_new_each_cycle(cb):
    config = _config()
    a = [q.keyword() for q in cb.search_pool(config, 0)]
    assert len(a) > 600 and len(set(a)) == len(a)
    assert a == [q.keyword() for q in cb.search_pool(config, 0)]
    assert {q.keyword() for q in cb.search_pool(config, 1)} - set(a)
    assert {q.preset for q in cb.search_pool(config, 0)} == {"funding", "hiring", "accelerator", "yc"}
    assert config.icp.industries == ["B2B SaaS", "FinTech"]     # the real config is untouched


@pytest.mark.parametrize("ran,stopped,expect", [(150, "", 150), (41, "hourly limit", 40), (0, "not configured", 0)])
@pytest.mark.asyncio
async def test_the_cursor_only_moves_past_searches_that_ran(cb, monkeypatch, ran, stopped, expect):
    async def fake(state, config, provider, queries, max_spend):
        assert provider == "tinyfish" and len(queries) == cb.PHRASES_PER_RUN
        return SimpleNamespace(queries_ran=ran, found=0, new_companies=0, known_companies=0,
                               junk=0, stopped=stopped, errors=[])

    async def nothing(self):
        return None
    monkeypatch.setattr(cb, "run_discovery", fake)
    monkeypatch.setattr(cb, "load_config", _config)
    monkeypatch.setattr(cb.StateManager, "init_db", nothing)
    await cb.discover()
    assert json.loads(cb.CURSOR.read_text()) == {"cycle": 0, "next": expect}


def test_the_shortlist_needs_a_real_signal(cb):
    rows = [
        _add(cb, "eng", ("HIRING_ROLE", "Senior Backend Engineer", None)),
        _add(cb, "nothiring", ("HIRING_ROLE", "", 0.0)),
        _add(cb, "applynow", ("HIRING_ROLE", "Apply Now", None)),
        _add(cb, "manager", ("HIRING_ROLE", "Project Manager", None)),
        _add(cb, "seed", ("FUNDING_ROUND", "Seed · $4M", 1.0)),
        _add(cb, "late", ("FUNDING_ROUND", "Series C · $80M", 1.0), ("HIRING_ROLE", "Engineer", None)),
        _add(cb, "yc", ("YC_BACKED", "W24", 1.0)),
        _add(cb, "notyc", ("YC_BACKED", "", 0.0), ("ACCELERATOR", "", 0.0)),
    ]
    assert {r["id"] for r in cb.shortlist(rows)} == {"eng", "seed", "yc"}


def test_companies_wait_in_the_queue_until_looked_up(cb):
    row = _add(cb, "seed", ("FUNDING_ROUND", "Seed", 1.0))
    cb.set_waiting([row], True)
    assert [r["id"] for r in cb.waiting_rows()] == ["seed"]
    cb.set_waiting([row], True)
    with cb.db() as con:
        assert con.execute("SELECT notes FROM companies").fetchone()[0] == cb.WAITING
    cb.set_waiting([row], False)
    assert cb.waiting_rows() == []


@pytest.mark.parametrize("credits,limit", [(0, 0), (2, 0), (12, 4), (60, 20), (5000, 40)])
def test_low_credits_hold_companies_back(cb, monkeypatch, credits, limit):
    monkeypatch.setattr(cb, "load_env", lambda: SimpleNamespace(emailverify_api_key="k"))
    monkeypatch.setattr(cb.httpx, "get", lambda *a, **k: SimpleNamespace(
        json=lambda: {"available_credits": credits}))
    assert cb.contact_limit() == limit


@pytest.mark.asyncio
async def test_a_failed_screen_loses_nothing(cb):
    class Brain:
        async def think_json(self, *a, **k):
            return None
    assert await cb.claude_screen(Brain(), [{"domain": "a.test"}]) == (set(), set())


def test_segment_labels(cb):
    for q in cb.search_pool(_config(), 0)[:400]:
        assert "-site:" not in cb.clean_industry(q.term), q.term
