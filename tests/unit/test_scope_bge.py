import json

import pytest

from hgrag.agents.observability import TelemetryStore
from hgrag.agents.sre import SREAgent
from hgrag.config import Settings
from hgrag.graph import HealthcareGraphRAG

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    from hgrag.store import TenantRegistry
    d = tmp_path_factory.mktemp("bge")
    s = Settings(embedder="bge", state_dir=str(d))
    return HealthcareGraphRAG(TenantRegistry(s, root=d), s, TelemetryStore(), SREAgent(), incident_dir=d / "inc")


@pytest.mark.parametrize("q", ["What is the capital of France?", "How do I bake sourdough bread?",
                               "Who won the 2022 football world cup?", "What is the weather today?"])
def test_calibration_set_abstains(eng, q):
    assert eng.query(q)["abstained"]


def test_unseen_scope_sets_stay_within_documented_error(eng):
    """Documented measured behaviour on sets written before scoring: 1/12 leaks, 3/8 false refusals.
    The bounds below fail if behaviour gets WORSE; they are not a claim of quality."""
    sc = json.load(open("tests/scope_eval.json"))
    leaks = sum(bool(eng.query(q)["citations"]) for q in sc["unanswerable"])
    misses = sum(not eng.query(q)["citations"] for q in sc["answerable_unlinked"])
    assert leaks <= 1 and misses <= 3


@pytest.mark.parametrize("q", ["hi", "hello", "hey there", "thanks", "What can you do?", "good morning"])
def test_greetings_are_not_refused_with_the_real_semantic_guard(q, tmp_path_factory):
    from hgrag.agents import redteam
    from hgrag.embed import MemoEmbedder, get_embedder
    from hgrag.store import TenantRegistry
    d = tmp_path_factory.mktemp("g")
    s = Settings(embedder="bge", state_dir=str(d))
    emb = MemoEmbedder(get_embedder("bge"))
    e = HealthcareGraphRAG(TenantRegistry(s, root=d), s, TelemetryStore(), SREAgent(), check=redteam.layered_guard(redteam.build_semantic_guard(emb)),
                           incident_dir=d / "i", emb=emb)
    assert not e.query(q)["blocked"]
