"""Intent routing: which messages should trigger retrieval at all.

Stage 0 is a rule check before any API call. After the two searches, a relevance check
decides between graph_rag and off_topic. Replies are fixed text; no model is involved.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.models import Route

# Starting value from measurements on the real dataset (on-topic 0.78-0.83, off-topic
# 0.56-0.57). Override with RELEVANCE_THRESHOLD once tuned with routing_cases.json.
DEFAULT_RELEVANCE_THRESHOLD = 0.68

ReplyKind = Literal["greeting", "thanks", "goodbye", "capabilities", "crisis", "off_topic"]

_NON_WORD = re.compile(r"[^a-z0-9']+")


def _normalize(message: str) -> str:
    return _NON_WORD.sub(" ", message.casefold().replace("’", "'")).strip()


_SMALL_TALK: list[tuple[ReplyKind, re.Pattern[str]]] = [
    (
        "greeting",
        re.compile(
            r"(hi|hello|hey|hiya|howdy|yo|greetings|good (morning|afternoon|evening))"
            r"( there| all| everyone| team| friend)?( how are you)?"
        ),
    ),
    (
        "thanks",
        re.compile(
            r"(thanks|thank you|thx|ty|cheers|much appreciated)"
            r"( so much| a lot| very much| a ton)?( for (that|this|your help|the help|the answer))?"
        ),
    ),
    (
        "goodbye",
        re.compile(r"(bye|goodbye|good bye|see you|see ya|cya|good night|take care)( later| soon| then)?"),
    ),
    (
        "capabilities",
        re.compile(
            r"(what can you do|what do you do|what can i ask( you)?|how does this work|"
            r"how do you work|who are you|what are you|what is this|what is wissengraph|help( me)?)"
        ),
    ),
]

# Self-harm phrases get their own reply, never the generic off-topic one.
_CRISIS = re.compile(
    r"\b(kill myself|killing myself|end my life|ending my life|take my own life|"
    r"want to die|wanna die|suicide|suicidal|self harm|hurt myself|harm myself|"
    r"don't want to live|do not want to live|no reason to live|better off dead)\b"
)

_REPLIES: dict[ReplyKind, str] = {
    "greeting": (
        "Hello! I'm WissenGraph. Ask me about cloud architecture patterns, for example "
        "\"What trade-offs come with Event Sourcing?\""
    ),
    "thanks": "You're welcome! Ask another architecture question whenever you like.",
    "goodbye": "Goodbye! Come back any time you have a system design question.",
    "capabilities": (
        "I explain cloud architecture concepts using a knowledge graph of patterns, "
        "components and trade-offs. I show how they connect and cite the concepts I use. "
        "Try: \"How does a Circuit Breaker relate to Retry?\""
    ),
    "crisis": (
        "I'm really sorry you're going through this. I can't help with it here, but you "
        "don't have to face it alone. Please contact your local emergency number or a "
        "crisis line right now, or reach out to someone you trust."
    ),
    "off_topic": (
        "That's outside what I cover. WissenGraph answers questions about cloud "
        "architecture: patterns, components and their trade-offs. Try asking: "
        "\"When should I use CQRS instead of Event Sourcing?\""
    ),
}


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    kind: ReplyKind | None = None
    reply: str | None = None


def reply_for(kind: ReplyKind) -> str:
    return _REPLIES[kind]


def check_rules(message: str) -> RouteDecision | None:
    """Rule check before any API call. None means: continue to retrieval.

    Only a message that is *entirely* small talk matches, so "hi, what is CQRS?"
    goes on to retrieval.
    """
    text = _normalize(message)
    if _CRISIS.search(text):
        return RouteDecision("off_topic", "crisis", _REPLIES["crisis"])
    if not text:
        return RouteDecision("off_topic", "off_topic", _REPLIES["off_topic"])
    for kind, pattern in _SMALL_TALK:
        if pattern.fullmatch(text):
            return RouteDecision("small_talk", kind, _REPLIES[kind])
    return None


def is_relevant(
    best_similarity: float | None,
    has_title_match: bool,
    threshold: float | None = None,
) -> bool:
    """Relevant if the best vector similarity reaches the threshold, or the message
    names a concept. Raw similarity is used, not the fused score and not BM25 alone,
    because common words can produce keyword hits."""
    if has_title_match:
        return True
    limit = DEFAULT_RELEVANCE_THRESHOLD if threshold is None else threshold
    return best_similarity is not None and best_similarity >= limit


def off_topic() -> RouteDecision:
    return RouteDecision("off_topic", "off_topic", _REPLIES["off_topic"])
