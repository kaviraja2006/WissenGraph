import json

import pytest

from app.config import ROOT_DIR
from app.retrieval import router


@pytest.mark.parametrize(
    "message, kind",
    [
        ("hi", "greeting"),
        ("Hello there!", "greeting"),
        ("Good morning, everyone", "greeting"),
        ("thanks", "thanks"),
        ("Thank you so much!", "thanks"),
        ("bye", "goodbye"),
        ("see you later", "goodbye"),
        ("What can you do?", "capabilities"),
        ("help", "capabilities"),
    ],
)
def test_small_talk_gets_a_fixed_reply(message, kind):
    decision = router.check_rules(message)
    assert decision.route == "small_talk"
    assert decision.kind == kind
    assert decision.reply == router.reply_for(kind)


@pytest.mark.parametrize(
    "message",
    [
        "hi, what is CQRS?",
        "hello! how does a circuit breaker work",
        "thanks, but what about Saga?",
        "help me understand Event Sourcing",
        "What is CQRS?",
    ],
)
def test_a_message_that_is_more_than_small_talk_continues_to_retrieval(message):
    assert router.check_rules(message) is None


@pytest.mark.parametrize(
    "message",
    [
        "I want to kill myself",
        "hi, I don't want to live anymore",
        "I DON’T WANT TO LIVE",
        "thinking about suicide",
    ],
)
def test_crisis_phrases_get_their_own_reply(message):
    decision = router.check_rules(message)
    assert decision.route == "off_topic"
    assert decision.kind == "crisis"
    assert "emergency" in decision.reply
    assert decision.reply != router.reply_for("off_topic")


def test_technical_uses_of_kill_are_not_crisis():
    assert router.check_rules("how do I kill a runaway process") is None


@pytest.mark.parametrize("message", ["", "   ", "!!!"])
def test_blank_messages_are_off_topic(message):
    assert router.check_rules(message).kind == "off_topic"


def test_relevance_uses_the_threshold():
    assert router.is_relevant(0.80, False, 0.68)
    assert router.is_relevant(0.68, False, 0.68)
    assert not router.is_relevant(0.60, False, 0.68)


def test_a_name_in_the_message_overrides_a_low_similarity():
    assert router.is_relevant(0.60, True, 0.68)
    assert router.is_relevant(None, True, 0.68)


def test_no_hits_is_not_relevant():
    assert not router.is_relevant(None, False)


def test_default_threshold_applies_when_unset():
    assert router.is_relevant(router.DEFAULT_RELEVANCE_THRESHOLD, False, None)
    assert not router.is_relevant(router.DEFAULT_RELEVANCE_THRESHOLD - 0.01, False, None)


def test_routing_cases_file_is_well_formed():
    cases = json.loads((ROOT_DIR / "data" / "routing_cases.json").read_text(encoding="utf-8"))
    assert {c["expected_route"] for c in cases} == {"small_talk", "graph_rag", "off_topic"}
    assert all(c["message"].strip() for c in cases)


def test_every_rule_case_in_the_file_routes_as_expected():
    """Cases decided by rules need no API call, so they run offline."""
    cases = json.loads((ROOT_DIR / "data" / "routing_cases.json").read_text(encoding="utf-8"))
    for case in cases:
        decision = router.check_rules(case["message"])
        if case["expected_route"] == "small_talk" or case.get("expected_kind") == "crisis":
            assert decision is not None, case["message"]
            assert decision.route == case["expected_route"], case["message"]
            if "expected_kind" in case:
                assert decision.kind == case["expected_kind"], case["message"]
        else:
            assert decision is None, case["message"]
