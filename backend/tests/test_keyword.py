import pytest

from app.kb import KnowledgeBase, load_knowledge_base
from app.models import Node
from app.retrieval.keyword import KnowledgeIndex, tokenize

PREFIX = {1: "dom", 2: "pat", 3: "cmp", 4: "trd"}


def node(slug: str, title: str, level: int = 2, aliases=(), description: str = "text", tags=()):
    return Node(
        id=f"{PREFIX[level]}-{slug}",
        title=title,
        level=level,
        domain="D",
        summary="s",
        description=description,
        aliases=list(aliases),
        tags=list(tags),
    )


def index(*nodes: Node) -> KnowledgeIndex:
    return KnowledgeIndex(KnowledgeBase(nodes=list(nodes), edges=[]))


def test_tokenize_splits_punctuation_and_lowercases():
    assert tokenize("Queue-Based Load Leveling") == ["queue", "based", "load", "leveling"]
    assert tokenize("CQRS?") == ["cqrs"]


def test_title_and_alias_match_whole_words_only():
    idx = index(node("saga", "Saga", aliases=["Distributed Saga"]), node("cap", "Cap Theorem"))
    assert idx.title_match_ids("what is a saga?") == ["pat-saga"]
    assert idx.title_match_ids("a distributed saga") == ["pat-saga"]
    assert idx.title_match_ids("sagas are great") == []  # not a whole-word match
    assert idx.title_match_ids("capital of France") == []


def test_multi_word_titles_match_across_punctuation():
    idx = index(node("qbll", "Queue-Based Load Leveling"))
    assert idx.title_match_ids("explain queue based load leveling") == ["pat-qbll"]
    assert idx.title_match_ids("explain Queue-Based Load Leveling please") == ["pat-qbll"]


def test_very_short_aliases_are_ignored_unless_allowlisted():
    idx = index(node("rr", "Round Robin", aliases=["RR"]))
    assert idx.title_match_ids("rr") == []
    assert idx.title_match_ids("round robin") == ["pat-rr"]
    lb = index(node("lb", "Load Balancing", aliases=["LB"]))
    assert lb.title_match_ids("how does an lb work") == ["pat-lb"]


def test_bm25_matches_plurals_and_inflections_but_names_stay_strict():
    idx = index(node("retry", "Retry"), node("cache", "Cache Aside"), node("saga", "Saga Pattern"))
    assert idx.bm25_search("retries", 3)[0][0] == "pat-retry"
    assert idx.bm25_search("caching", 3)[0][0] == "pat-cache"
    assert idx.bm25_search("sagas", 3)[0][0] == "pat-saga"
    assert idx.title_match_ids("retries") == []  # exact names are whole-word only


def test_a_name_inside_a_longer_matched_name_is_dropped():
    idx = index(
        node("queue", "Asynchronous Message Queue", level=3, aliases=["Message Queue"]),
        node("broker", "Message Queue Broker", level=3),
    )
    assert idx.title_match_ids("tell me about a message queue broker") == ["cmp-broker"]
    assert idx.title_match_ids("tell me about a message queue") == ["cmp-queue"]


def test_longer_names_come_first_then_message_order():
    idx = index(
        node("es", "Event Sourcing"),
        node("kafka", "Message Broker", level=3, aliases=["Kafka"]),
        node("cqrs", "CQRS"),
    )
    assert idx.title_match_ids("kafka with event sourcing and cqrs") == [
        "pat-es",  # two-word name first
        "cmp-kafka",  # then message order
        "pat-cqrs",
    ]


def test_a_shared_name_returns_every_owner_with_the_domain_last():
    idx = index(
        node("reliability", "Reliability", level=1, aliases=["Resilience"]),
        node("fault", "Fault Tolerance", aliases=["Resilience"]),
        node("other", "Other Domain", level=1, aliases=["Resilience"]),
    )
    assert idx.title_match_ids("resilience") == [
        "pat-fault",
        "dom-other",
        "dom-reliability",
    ]


def test_bm25_ranks_the_term_owner_first_and_ignores_unrelated_text():
    idx = index(
        node("a", "Alpha", description="handles zebra crossing traffic"),
        node("b", "Beta", description="manages giraffe feeding"),
        node("c", "Gamma", description="something else entirely"),
    )
    hits = idx.bm25_search("zebra", 8)
    assert [h[0] for h in hits] == ["pat-a"]
    assert hits[0][1] > 0
    assert idx.bm25_search("the of and", 8) == []  # stopwords only
    assert idx.bm25_search("unknownterm", 8) == []


def test_bm25_respects_k():
    idx = index(*[node(f"n{i}", f"Node {i}", description="shared word") for i in range(6)],
                node("x", "Other", description="different"))
    assert len(idx.bm25_search("shared", 3)) == 3


def test_keyword_search_puts_name_matches_first_without_duplicates():
    idx = index(
        node("a", "Alpha", description="mentions beta pattern a lot"),
        node("b", "Beta"),
        node("c", "Gamma", description="beta beta beta"),
    )
    result, titles = idx.keyword_search("beta", 8)
    assert titles == ["pat-b"]
    assert result[0] == "pat-b"
    assert len(result) == len(set(result))
    assert set(result) == {"pat-a", "pat-b", "pat-c"}
    assert idx.keyword_search("beta", 2)[0] == result[:2]


def test_empty_knowledge_base_returns_nothing():
    idx = index()
    assert idx.keyword_search("anything", 5) == ([], [])
    assert idx.title_match_ids("anything") == []


# --- real dataset (offline) ----------------------------------------------------


@pytest.fixture(scope="module")
def real() -> KnowledgeIndex:
    return KnowledgeIndex(load_knowledge_base())


def test_real_data_resilience_prefers_the_pattern_over_the_domain(real):
    ids = real.title_match_ids("resilience")
    assert ids[0] == "pat-fault-tolerance"
    assert "dom-reliability" in ids
    assert ids.index("pat-fault-tolerance") < ids.index("dom-reliability")


def test_real_data_kafka_finds_the_message_broker_node(real):
    assert "cmp-message-broker" in real.title_match_ids("what about kafka?")


def test_real_data_event_sourcing_question_finds_expected_names(real):
    q = "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur?"
    ids = real.title_match_ids(q)
    assert ids[0] == "pat-event-sourcing"
    assert "cmp-message-broker" in ids


def test_real_data_off_topic_text_names_nothing(real):
    for q in ["meaning of life", "I feel sad today", "best pizza topping"]:
        assert real.title_match_ids(q) == [], q
