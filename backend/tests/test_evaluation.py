import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import ROOT_DIR
from app.evaluation import (
    QuestionFileError,
    aggregate,
    edge_present,
    load_questions,
    max_precision,
    median,
    median_latency,
    precision_recall,
    retrieved_ids,
    score_question,
    Question,
)
from app.kb import load_knowledge_base
from app.models import Edge, Subgraph, SubgraphNode

QUESTIONS = ROOT_DIR / "data" / "eval_questions.json"


def sg(nodes: list[tuple[str, str]], edges=()) -> Subgraph:
    return Subgraph(
        nodes=[
            SubgraphNode(
                id=i, title=i, level=1 if i.startswith("dom-") else 2, domain="D", summary="s", description="d", role=role, score=0.5
            )
            for i, role in nodes
        ],
        edges=[Edge(source=s, target=d, type=t, note="n") for s, t, d in edges],
    )


# --- the shipped question file ------------------------------------------------------------


def test_the_shipped_questions_are_valid_against_the_knowledge_base():
    qs = load_questions(QUESTIONS, load_knowledge_base())
    assert len(qs) == 20
    assert len({q.id for q in qs}) == 20
    assert sum(1 for q in qs if len(q.expected_edges) >= 2) >= 10  # mostly multi-hop
    assert sum(1 for q in qs if len(q.expected_edges) >= 3) >= 8  # includes deep (3+ edge) chains


def test_a_bad_reference_fails_loudly(tmp_path):
    bad = tmp_path / "q.json"
    bad.write_text(json.dumps([{
        "id": "x", "question": "q", "expected_nodes": ["pat-nope", "pat-retry"],
        "expected_edges": [["pat-retry", "CAUSES_TRADEOFF", "pat-circuit-breaker"]],
    }]), encoding="utf-8")
    with pytest.raises(QuestionFileError) as e:
        load_questions(bad, load_knowledge_base())
    message = str(e.value)
    assert "unknown node pat-nope" in message
    assert "not in the knowledge base" in message
    assert "not listed in expected_nodes" in message


# --- metrics -------------------------------------------------------------------------------


def test_retrieved_ids_skip_context_and_stop_at_k():
    g = sg([("pat-a", "anchor"), ("pat-b", "primary"), ("dom-x", "context"), ("pat-c", "match"), ("pat-d", "neighbor"),
            ("pat-e", "neighbor"), ("pat-f", "neighbor")])
    assert retrieved_ids(g) == ["pat-a", "pat-b", "pat-c", "pat-d", "pat-e"]


def test_precision_divides_by_k_so_it_has_a_ceiling():
    p, r = precision_recall(["pat-a", "pat-b", "pat-x", "pat-y", "pat-z"], ("pat-a", "pat-b", "pat-c"))
    assert p == pytest.approx(2 / 5) and r == pytest.approx(2 / 3)
    assert max_precision(("pat-a", "pat-b", "pat-c")) == pytest.approx(3 / 5)
    assert max_precision(tuple("pat-" + ch for ch in "abcdefg")) == 1.0


def test_edges_match_in_direction_except_for_symmetric_types():
    g = sg([("pat-a", "anchor"), ("pat-b", "primary")], [("pat-a", "CAUSES_TRADEOFF", "pat-b"), ("pat-a", "ALTERNATIVE_TO", "pat-b")])
    assert edge_present(("pat-a", "CAUSES_TRADEOFF", "pat-b"), g)
    assert not edge_present(("pat-b", "CAUSES_TRADEOFF", "pat-a"), g)
    assert edge_present(("pat-b", "ALTERNATIVE_TO", "pat-a"), g)
    assert not edge_present(("pat-a", "MITIGATED_BY", "pat-b"), g)


def test_score_question_reports_found_and_missed_pieces():
    q = Question("q", "?", ("pat-a", "pat-b", "pat-c"), (("pat-a", "CAUSES_TRADEOFF", "pat-b"), ("pat-b", "MITIGATED_BY", "pat-c")))
    g = sg([("pat-a", "anchor"), ("pat-b", "primary")], [("pat-a", "CAUSES_TRADEOFF", "pat-b")])
    row = score_question(q, g)
    assert row["missed_nodes"] == ["pat-c"]
    assert row["edges_found"] == 1 and row["chain_complete"] is False and row["multi_hop"] is True
    assert row["recall"] == pytest.approx(2 / 3, abs=1e-3)


def test_aggregate_only_counts_multi_hop_questions_for_chain_accuracy():
    rows = [
        {"precision": 0.4, "max_precision": 0.6, "recall": 1.0, "edges_found": 2, "expected_edges": [1, 2], "multi_hop": True, "chain_complete": True},
        {"precision": 0.2, "max_precision": 0.4, "recall": 0.5, "edges_found": 0, "expected_edges": [1, 2], "multi_hop": True, "chain_complete": False},
        {"precision": 0.4, "max_precision": 0.4, "recall": 1.0, "edges_found": 1, "expected_edges": [1], "multi_hop": False, "chain_complete": True},
    ]
    a = aggregate(rows)
    assert a["multi_hop_questions"] == 2 and a["multi_hop_accuracy"] == 0.5
    assert a["recall_at_5"] == pytest.approx(0.833, abs=1e-3)
    assert a["edge_recall"] == 0.6
    assert aggregate([])["precision_at_5"] is None


def test_median_helpers_ignore_missing_values():
    assert median([1, None, 3, 100]) == 3
    assert median([None]) is None
    lat = median_latency([{"embed_ms": 10, "total_ms": 100}, {"embed_ms": 30, "total_ms": 300}])
    assert lat["embed_ms"] == 20 and lat["graph_ms"] is None


# --- API ------------------------------------------------------------------------------------


def test_benchmark_route_serves_results_or_explains_what_to_run(tmp_path, monkeypatch, blank_settings):
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    with TestClient(main.app) as c:
        monkeypatch.setattr(main, "BENCHMARK_PATH", tmp_path / "missing.json")
        r = c.get("/api/benchmark")
        assert r.status_code == 404 and "eval.py" in r.json()["detail"]

        good = tmp_path / "results.json"
        good.write_text(json.dumps({"retrieval": {"questions": 15}}), encoding="utf-8")
        monkeypatch.setattr(main, "BENCHMARK_PATH", good)
        assert c.get("/api/benchmark").json() == {"retrieval": {"questions": 15}}

        good.write_text("{broken", encoding="utf-8")
        assert c.get("/api/benchmark").status_code == 500
