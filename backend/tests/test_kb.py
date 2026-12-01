import json

import pytest

from app.kb import KnowledgeBase, KnowledgeBaseError, embedding_text, load_knowledge_base, validate
from app.models import Edge, Node


def node(id, level, title=None, domain="Reliability", **kw):
    return Node(
        id=id, level=level, title=title or id, domain=domain,
        summary="s", description="d", **kw,
    )


def edge(source, target, type="PART_OF"):
    return Edge(source=source, target=target, type=type, note="n")


def good_kb():
    return KnowledgeBase(
        nodes=[
            node("dom-reliability", 1, "Reliability"),
            node("pat-retry", 2, "Retry"),
            node("cmp-backoff", 3, "Backoff"),
            node("trd-storm", 4, "Retry Storm"),
        ],
        edges=[
            edge("pat-retry", "dom-reliability"),
            edge("cmp-backoff", "pat-retry"),
            edge("pat-retry", "cmp-backoff", "DEPENDS_ON"),
            edge("pat-retry", "trd-storm", "CAUSES_TRADEOFF"),
            edge("trd-storm", "pat-retry", "MITIGATED_BY"),
            edge("trd-storm", "pat-retry"),
        ],
    )


def test_valid_knowledge_base_passes():
    report = validate(good_kb())
    assert report.ok, report.errors


def errors_for(kb):
    return " | ".join(validate(kb).errors)


def test_duplicate_node_id():
    kb = good_kb()
    kb.nodes.append(node("pat-retry", 2, "Other"))
    assert "Duplicate node id: pat-retry" in errors_for(kb)


def test_unknown_edge_endpoint():
    kb = good_kb()
    kb.edges.append(edge("pat-retry", "pat-ghost", "DEPENDS_ON"))
    assert "unknown node 'pat-ghost'" in errors_for(kb)


def test_duplicate_edge_and_self_loop():
    kb = good_kb()
    kb.edges.append(edge("pat-retry", "cmp-backoff", "DEPENDS_ON"))
    kb.edges.append(edge("pat-retry", "pat-retry", "DEPENDS_ON"))
    text = errors_for(kb)
    assert "Duplicate edge" in text and "Self-loop" in text


def test_alternative_to_stored_once():
    kb = good_kb()
    kb.nodes.append(node("pat-other", 2, "Other"))
    kb.edges += [
        edge("pat-other", "dom-reliability"),
        edge("pat-retry", "pat-other", "ALTERNATIVE_TO"),
        edge("pat-other", "pat-retry", "ALTERNATIVE_TO"),
    ]
    assert "both directions" in errors_for(kb)


def test_part_of_must_point_upwards():
    kb = good_kb()
    kb.edges.append(edge("pat-retry", "trd-storm"))
    assert "PART_OF must point to a higher level" in errors_for(kb)


def test_orphan_and_missing_domain_path():
    kb = good_kb()
    kb.nodes.append(node("pat-lonely", 2, "Lonely"))
    text = errors_for(kb)
    assert "Orphan node" in text and "No PART_OF path to a domain: pat-lonely" in text


def test_convention_problems_are_warnings_not_errors():
    kb = good_kb()
    kb.edges.append(edge("pat-retry", "cmp-backoff", "CAUSES_TRADEOFF"))
    report = validate(kb)
    assert report.ok
    assert any("CAUSES_TRADEOFF usually targets a level 4" in w for w in report.warnings)


def test_shared_names_are_reported():
    kb = good_kb()
    kb.nodes[1].aliases.append("Reliability")
    assert any("shared by" in w for w in validate(kb).warnings)


def test_embedding_text_uses_title_aliases_summary_description_and_tags():
    n = node("pat-retry", 2, "Retry", tags=["resilience"], aliases=["Retry Storm"])
    assert embedding_text(n) == "Retry\nAlso known as: Retry Storm\ns\nd\nTags: resilience"
    assert embedding_text(node("pat-retry", 2, "Retry")) == "Retry\ns\nd"


def test_load_errors_are_readable(tmp_path):
    with pytest.raises(KnowledgeBaseError, match="not found"):
        load_knowledge_base(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Invalid JSON"):
        load_knowledge_base(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"nodes": [{"id": "x"}], "edges": []}), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Schema errors"):
        load_knowledge_base(wrong)


def test_the_real_dataset_has_no_errors():
    report = validate(load_knowledge_base())
    assert report.ok, report.errors
