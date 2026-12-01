"""In-memory knowledge index: exact title/alias matching and BM25 keyword search.

Built once at startup from knowledge_base.json. Restart the API after re-ingesting.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.kb import KnowledgeBase
from app.models import Node

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its of on or "
    "so than that the their then there these they this to was we what when which "
    "who why will with would you your "
    # question framing, not concepts
    "about between choose difference differences explain prevent should system systems "
    "design workflow versus vs using use used".split()
)
# One or two letter names match ordinary words too often to be reliable, except these.
MIN_NAME_CHARS = 3
SHORT_NAME_ALLOWLIST = frozenset({"lb"})


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens: 'Queue-Based Load Leveling' -> 4 tokens."""
    return _TOKEN.findall(text.casefold())


def stem(token: str) -> str:
    """Tiny suffix stripper so "retries", "sagas" and "caching" meet "retry", "saga" and
    "cache". For BM25 only: exact name matching stays whole-word. It does not need to give
    real words, only the same string for related forms."""
    t = token
    if len(t) <= 3 or t.isdigit():
        return t
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("sses"):
        t = t[:-2]
    elif t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    return t


def _search_tokens(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if t not in _STOPWORDS]


@dataclass(frozen=True)
class NameMatch:
    node_id: str
    name: str
    start: int  # token position in the message
    end: int  # exclusive


class KnowledgeIndex:
    def __init__(self, kb: KnowledgeBase) -> None:
        self.nodes: dict[str, Node] = {n.id: n for n in kb.nodes}
        self._ids = [n.id for n in kb.nodes]
        self.edges = list(kb.edges)
        # Edges by node, built once, so a node lookup does not scan the whole graph.
        self.outgoing: dict[str, list] = defaultdict(list)
        self.incoming: dict[str, list] = defaultdict(list)
        for e in kb.edges:
            self.outgoing[e.source].append(e)
            self.incoming[e.target].append(e)
        # Meaning-carrying edges per node (PART_OF excluded): how much of a hub it is.
        self.degree: dict[str, int] = defaultdict(int)
        for e in kb.edges:
            if e.type.value != "PART_OF":
                self.degree[e.source] += 1
                self.degree[e.target] += 1

        # Title and aliases are repeated so a name hit outweighs a passing mention.
        corpus = [
            _search_tokens(
                " ".join([n.title] * 2 + n.aliases * 2 + n.tags + [n.description])
            )
            for n in kb.nodes
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

        owners: dict[tuple[str, ...], dict[str, str]] = defaultdict(dict)
        for node in kb.nodes:
            for name in [node.title, *node.aliases]:
                tokens = tuple(tokenize(name))
                short = len("".join(tokens)) < MIN_NAME_CHARS
                if not tokens or (short and "".join(tokens) not in SHORT_NAME_ALLOWLIST):
                    continue
                owners[tokens].setdefault(node.id, name)
        self._names = dict(owners)
        self._max_name_tokens = max((len(t) for t in self._names), default=0)

    def __len__(self) -> int:
        return len(self._ids)

    # --- exact names ---------------------------------------------------------

    def name_matches(self, message: str) -> list[NameMatch]:
        """Titles and aliases that appear in the message as whole words.

        A name that sits entirely inside a longer matched name is dropped, so
        "message queue broker" does not also report "message queue".
        """
        words = tokenize(message)
        found: list[NameMatch] = []
        for start in range(len(words)):
            for length in range(1, min(self._max_name_tokens, len(words) - start) + 1):
                owners = self._names.get(tuple(words[start : start + length]))
                if owners:
                    found.extend(
                        NameMatch(node_id, name, start, start + length)
                        for node_id, name in owners.items()
                    )
        return [m for m in found if not _inside_longer(m, found)]

    def title_match_ids(self, message: str) -> list[str]:
        """Node ids named in the message, best anchor first.

        Longer names first, then earlier in the message. When one name is owned by
        several nodes, all owners are returned, but a level 1 domain comes after a
        more specific (level 2-4) owner, so "resilience" anchors on the Fault
        Tolerance pattern before the broad Reliability domain.
        """
        by_name: dict[tuple[int, int, int], list[NameMatch]] = defaultdict(list)
        for m in self.name_matches(message):
            by_name[(-(m.end - m.start), m.start, m.end)].append(m)

        ordered: list[str] = []
        for key in sorted(by_name):
            group = sorted(
                by_name[key],
                key=lambda m: (self.nodes[m.node_id].level == 1, m.node_id),
            )
            for m in group:
                if m.node_id not in ordered:
                    ordered.append(m.node_id)
        return ordered

    # --- BM25 ----------------------------------------------------------------

    def bm25_search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top k nodes with a BM25 score above zero."""
        tokens = _search_tokens(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            ((self._ids[i], float(s)) for i, s in enumerate(scores) if s > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return ranked[:k]

    def keyword_search(self, query: str, k: int) -> tuple[list[str], list[str]]:
        """Returns (keyword ids, title ids), matching names once.

        Keyword ids: title and alias matches first, then BM25 hits, at most k.
        Title ids: every node the message names, best anchor first (not truncated).
        """
        titles = self.title_match_ids(query)
        merged = list(titles)
        for node_id, _ in self.bm25_search(query, k):
            if node_id not in merged:
                merged.append(node_id)
        return merged[:k], titles


def _inside_longer(match: NameMatch, all_matches: list[NameMatch]) -> bool:
    size = match.end - match.start
    return any(
        o.start <= match.start
        and match.end <= o.end
        and (o.end - o.start) > size
        for o in all_matches
    )
