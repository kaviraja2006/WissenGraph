"""Benchmark metrics. Pure functions: no network, so they are unit tested.

Retrieved nodes are the first K non-context nodes of the subgraph, in the order the ranker
returns them (anchors, then primary, then text matches, then neighbors). Parent domains are
context for the reader, not retrieval results, so they are not counted.
"""

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.kb import KnowledgeBase
from app.models import Subgraph

K = 5
MULTI_HOP_MIN_EDGES = 2  # a question needs a chain of at least this many edges to count as multi-hop
SYMMETRIC = {"ALTERNATIVE_TO"}  # stored in one direction, true in both

EdgeKey = tuple[str, str, str]


class QuestionFileError(ValueError):
    pass


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected_nodes: tuple[str, ...]
    expected_edges: tuple[EdgeKey, ...]


def load_questions(path: Path, kb: KnowledgeBase) -> list[Question]:
    """Read the question file and check it against the knowledge base, so a typo in an
    expected id fails loudly instead of silently lowering a score."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QuestionFileError(f"cannot read {path}: {exc}") from None

    nodes = {n.id for n in kb.nodes}
    kb_edges = {(e.source, e.type.value, e.target) for e in kb.edges}
    errors: list[str] = []
    questions: list[Question] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        qid = item.get("id", f"#{i}")
        if qid in seen:
            errors.append(f"{qid}: duplicate id")
        seen.add(qid)
        if not item.get("question"):
            errors.append(f"{qid}: missing question text")
        expected_nodes = tuple(item.get("expected_nodes", []))
        expected_edges = tuple(tuple(e) for e in item.get("expected_edges", []))
        if not expected_nodes:
            errors.append(f"{qid}: no expected_nodes")
        for n in expected_nodes:
            if n not in nodes:
                errors.append(f"{qid}: unknown node {n}")
        for e in expected_edges:
            if len(e) != 3:
                errors.append(f"{qid}: bad edge {e}")
                continue
            s, t, d = e
            if (s, t, d) not in kb_edges and not (t in SYMMETRIC and (d, t, s) in kb_edges):
                errors.append(f"{qid}: edge {s} {t} {d} is not in the knowledge base")
            for end in (s, d):
                if end not in expected_nodes:
                    errors.append(f"{qid}: edge end {end} is not listed in expected_nodes")
        questions.append(Question(qid, item.get("question", ""), expected_nodes, expected_edges))
    if errors:
        raise QuestionFileError("\n".join(errors))
    return questions


def retrieved_ids(subgraph: Subgraph, k: int = K) -> list[str]:
    return [n.id for n in subgraph.nodes if n.role != "context"][:k]


def precision_recall(retrieved: list[str], expected: tuple[str, ...], k: int = K) -> tuple[float, float]:
    """Precision@k divides by k, so it cannot reach 1.0 when fewer than k nodes are expected:
    read it together with recall (and `max_precision`)."""
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / k, hits / len(expected)


def max_precision(expected: tuple[str, ...], k: int = K) -> float:
    return min(1.0, len(expected) / k)


def edge_present(edge: EdgeKey, subgraph: Subgraph) -> bool:
    s, t, d = edge
    for e in subgraph.edges:
        if e.type.value != t:
            continue
        if (e.source, e.target) == (s, d) or (t in SYMMETRIC and (e.source, e.target) == (d, s)):
            return True
    return False


def score_question(q: Question, subgraph: Subgraph, k: int = K) -> dict:
    retrieved = retrieved_ids(subgraph, k)
    precision, recall = precision_recall(retrieved, q.expected_nodes, k)
    edges = [{"source": s, "type": t, "target": d, "found": edge_present((s, t, d), subgraph)} for s, t, d in q.expected_edges]
    found_edges = sum(e["found"] for e in edges)
    return {
        "id": q.id,
        "question": q.question,
        "expected_nodes": list(q.expected_nodes),
        "retrieved_nodes": retrieved,
        "missed_nodes": [n for n in q.expected_nodes if n not in retrieved],
        "precision": round(precision, 3),
        "max_precision": round(max_precision(q.expected_nodes, k), 3),
        "recall": round(recall, 3),
        "expected_edges": edges,
        "edges_found": found_edges,
        "multi_hop": len(q.expected_edges) >= MULTI_HOP_MIN_EDGES,
        "chain_complete": found_edges == len(edges),
    }


def median(values: Sequence[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    multi = [r for r in rows if r["multi_hop"]]
    total_edges = sum(len(r["expected_edges"]) for r in rows)
    return {
        "questions": n,
        "precision_at_5": round(sum(r["precision"] for r in rows) / n, 3) if n else None,
        "max_precision_at_5": round(sum(r["max_precision"] for r in rows) / n, 3) if n else None,
        "recall_at_5": round(sum(r["recall"] for r in rows) / n, 3) if n else None,
        "edge_recall": round(sum(r["edges_found"] for r in rows) / total_edges, 3) if total_edges else None,
        "multi_hop_questions": len(multi),
        "multi_hop_accuracy": round(sum(r["chain_complete"] for r in multi) / len(multi), 3) if multi else None,
    }


STAGES = ("route_ms", "embed_ms", "vector_ms", "keyword_ms", "graph_ms", "rank_ms", "total_ms")


def median_latency(telemetries: list[dict]) -> dict[str, float | None]:
    return {s: median([t.get(s) for t in telemetries]) for s in STAGES}
