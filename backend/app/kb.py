"""Load and validate the knowledge base file before it is written to any store."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.config import ROOT_DIR
from app.models import Edge, EdgeType, Node

DEFAULT_KB_PATH = ROOT_DIR / "data" / "knowledge_base.json"


class KnowledgeBase(BaseModel):
    nodes: list[Node]
    edges: list[Edge]


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class KnowledgeBaseError(ValueError):
    """The file could not be read or does not match the schema."""


def load_knowledge_base(path: Path = DEFAULT_KB_PATH) -> KnowledgeBase:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KnowledgeBaseError(f"File not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise KnowledgeBaseError(f"Invalid JSON in {path}: {exc}") from None
    try:
        return KnowledgeBase.model_validate(raw)
    except ValidationError as exc:
        lines = [
            f"  {'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()[:20]
        ]
        more = "" if len(exc.errors()) <= 20 else f"\n  ... and {len(exc.errors()) - 20} more"
        raise KnowledgeBaseError("Schema errors:\n" + "\n".join(lines) + more) from None


def embedding_text(node: Node) -> str:
    """The text that is embedded for a node: title, aliases, summary, description and tags.
    Aliases carry acronyms and alternative phrasing ("ACL", "Retry Storm") that the
    description may not use. Changing this needs a re-run of ingest.py."""
    parts = [node.title]
    if node.aliases:
        parts.append("Also known as: " + ", ".join(node.aliases))
    parts += [node.summary, node.description]
    if node.tags:
        parts.append("Tags: " + ", ".join(node.tags))
    return "\n".join(parts)


def validate(kb: KnowledgeBase) -> Report:
    """Errors block ingestion. Warnings flag modelling conventions worth reviewing."""
    report = Report()
    err, warn = report.errors.append, report.warnings.append

    by_id: dict[str, Node] = {}
    for node in kb.nodes:
        if node.id in by_id:
            err(f"Duplicate node id: {node.id}")
        by_id[node.id] = node

    seen_edges: set[tuple[str, str, str]] = set()
    outgoing_part_of: dict[str, list[str]] = defaultdict(list)
    degree: Counter[str] = Counter()

    for e in kb.edges:
        label = f"{e.source} -[{e.type.value}]-> {e.target}"
        src, dst = by_id.get(e.source), by_id.get(e.target)
        if src is None or dst is None:
            missing = e.source if src is None else e.target
            err(f"Edge {label} refers to unknown node '{missing}'")
            continue
        if e.source == e.target:
            err(f"Self-loop: {label}")
            continue

        key = (e.source, e.target, e.type.value)
        if key in seen_edges:
            err(f"Duplicate edge: {label}")
        seen_edges.add(key)
        if e.type is EdgeType.ALTERNATIVE_TO and (e.target, e.source, e.type.value) in seen_edges:
            err(f"ALTERNATIVE_TO is stored once; both directions exist: {e.source} / {e.target}")

        degree[e.source] += 1
        degree[e.target] += 1

        if e.type is EdgeType.PART_OF:
            outgoing_part_of[e.source].append(e.target)
            if dst.level >= src.level:
                err(f"PART_OF must point to a higher level (lower number): {label}")
        elif e.type is EdgeType.CAUSES_TRADEOFF and dst.level != 4:
            warn(f"CAUSES_TRADEOFF usually targets a level 4 node: {label}")
        elif e.type is EdgeType.MITIGATED_BY and src.level != 4:
            warn(f"MITIGATED_BY usually starts at a level 4 node: {label}")

    domains = {n.title for n in kb.nodes if n.level == 1}
    for node in kb.nodes:
        if degree[node.id] == 0:
            err(f"Orphan node with no edges: {node.id}")
        if node.level == 1 and outgoing_part_of.get(node.id):
            err(f"Domain node must not be PART_OF anything: {node.id}")
        if node.level > 1 and not _reaches_domain(node.id, by_id, outgoing_part_of):
            err(f"No PART_OF path to a domain: {node.id}")
        if node.domain not in domains:
            warn(f"{node.id}: domain '{node.domain}' is not the title of any level 1 node")

    _check_names(kb, report)
    return report


def _reaches_domain(
    start: str, by_id: dict[str, Node], parents: dict[str, list[str]]
) -> bool:
    stack, seen = [start], set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if by_id[current].level == 1:
            return True
        stack.extend(p for p in parents.get(current, []) if p in by_id)
    return False


def _check_names(kb: KnowledgeBase, report: Report) -> None:
    """Titles and aliases are used for exact matching, so clashes cause wrong anchors."""
    owners: dict[str, set[str]] = defaultdict(set)
    for node in kb.nodes:
        for name in [node.title, *node.aliases]:
            owners[name.strip().casefold()].add(node.id)
    for name, ids in sorted(owners.items()):
        if len(ids) > 1:
            report.warnings.append(
                f"Name '{name}' is shared by {', '.join(sorted(ids))}"
            )
