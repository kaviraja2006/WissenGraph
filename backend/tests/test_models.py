import pytest
from pydantic import ValidationError

from app.models import Edge, GraphRAGResponse, Node, QueryRequest

NODE = {
    "id": "pat-event-sourcing",
    "title": "Event Sourcing",
    "level": 2,
    "domain": "Data Engineering",
    "summary": "State is stored as events.",
    "description": "State is stored as an append-only sequence of events.",
}


def test_valid_node():
    assert Node(**NODE).tags == []


@pytest.mark.parametrize(
    "change", [{"level": 5}, {"id": "cmp-event-sourcing"}, {"title": ""}]
)
def test_invalid_node_is_rejected(change):
    with pytest.raises(ValidationError):
        Node(**{**NODE, **change})


def test_unknown_edge_type_is_rejected():
    with pytest.raises(ValidationError):
        Edge(source="a", target="b", type="RELATED_TO", note="x")


def test_valid_edge():
    edge = Edge(source="pat-cqrs", target="trd-lag", type="CAUSES_TRADEOFF", note="x")
    assert edge.source == "pat-cqrs"


@pytest.mark.parametrize("field", ["source", "target"])
@pytest.mark.parametrize("bad_id", ["", "   ", "Not A Node Id"])
def test_malformed_edge_endpoint_is_rejected(field, bad_id):
    payload = {
        "source": "pat-cqrs",
        "target": "trd-lag",
        "type": "CAUSES_TRADEOFF",
        "note": "x",
        field: bad_id,
    }
    with pytest.raises(ValidationError):
        Edge(**payload)


def test_query_defaults():
    request = QueryRequest(question="  What is CQRS?  ")
    assert request.question == "What is CQRS?"
    assert request.max_hops == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "q", "max_hops": 4},
        {"question": "q", "provider": "openai"},
        {"question": "q", "model": "some-model"},
        {"question": "q", "provider": "openai", "model": ""},
        {"question": "q", "provider": "openai", "model": "   "},
        {"question": "q", "provider": "unknown", "model": "m"},
        {"question": "q", "api_key": "must-not-be-in-body"},
    ],
)
def test_invalid_query_is_rejected(payload):
    with pytest.raises(ValidationError):
        QueryRequest(**payload)


def test_non_graph_response_is_empty_by_default():
    response = GraphRAGResponse(route="small_talk", answer="Hello!")
    assert response.citations == []
    assert response.subgraph.nodes == []
    assert response.model is None
