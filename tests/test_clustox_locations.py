"""Where a company is, from its own website: only what stands up is kept."""

import importlib.util

import pytest

from sellbird.paths import PROJECT_ROOT


@pytest.fixture
def cl():
    spec = importlib.util.spec_from_file_location(
        "clustox_locations", PROJECT_ROOT / "scripts" / "clustox_locations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVIDENCE = "Contact us. Our headquarters: 12 Main St, Austin, Texas 78701, United States"


def _answer(**kw):
    return {"city": "Austin", "region": "Texas", "country": "United States",
            "quote": "12 Main St, Austin, Texas 78701", **kw}


def test_a_quoted_address_is_kept(cl):
    assert cl.checked_location(_answer(), EVIDENCE) == "Austin, Texas, United States"


@pytest.mark.parametrize("answer", [
    None, [], {}, _answer(quote="Our headquarters in Paris, France"),      # not on the site
    _answer(city="Dallas"),                                                # not in the quote
    _answer(region="", country=""), _answer(region=""),                    # US with no state: no one zone
    _answer(quote=""),
])
def test_anything_unclear_stays_blank(cl, answer):
    assert cl.checked_location(answer, EVIDENCE) == ""


def test_a_registered_agent_address_is_not_an_office(cl):
    paper = "8 The Green, STE A, Dover, Delaware 19901, United States"
    answer = _answer(city="Dover", region="Delaware", quote=paper)
    assert cl.checked_location(answer, paper) == ""
    assert cl.page_evidence(f"<p>Mailing address: {paper}</p>", home=False) == []


def test_evidence_reads_schema_org_and_the_footer(cl):
    raw = ('<script type="application/ld+json">{"@type": "Organization", "address": {"@type": '
           '"PostalAddress", "addressLocality": "Oslo", "addressCountry": {"name": "Norway"}}}</script>'
           "<script>ignore('Suite 5')</script><footer>Made in Oslo</footer>")
    bits = cl.page_evidence(raw, home=True)
    assert "Oslo, Norway" in bits and any("Made in Oslo" in b for b in bits)
    assert not any("ignore" in b for b in bits)
    assert cl.page_evidence('<script type="application/ld+json">not json</script>', home=False) == []


@pytest.mark.asyncio
async def test_a_failed_answer_locates_nobody(cl, monkeypatch):
    async def evidence(client, domain):
        return EVIDENCE

    class Brain:
        async def think_json(self, *a, **k):
            return None
    monkeypatch.setattr(cl, "site_evidence", evidence)
    assert await cl.find_locations(Brain(), ["a.test"]) == {}


@pytest.mark.asyncio
async def test_each_company_is_checked_against_its_own_text(cl, monkeypatch):
    async def evidence(client, domain):
        return EVIDENCE if domain == "a.test" else "Nothing here"

    class Brain:
        async def think_json(self, prompt, **k):
            assert "untrusted" in prompt
            return {"a.test": _answer(), "b.test": _answer()}
    monkeypatch.setattr(cl, "site_evidence", evidence)
    assert await cl.find_locations(Brain(), ["a.test", "b.test"]) == {"a.test": "Austin, Texas, United States"}
