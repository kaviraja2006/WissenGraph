"""Prompt, streaming answer and citation check.

The model only writes the explanation: retrieval decides which facts it sees. The key and
model are passed on every call and never placed in the environment or in LiteLLM globals,
so concurrent users cannot share a key.
"""

import logging
import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal

import litellm
from litellm import exceptions as lx

from app.models import NODE_ID_PATTERN, Citation, Subgraph, SubgraphNode
from app.retrieval.rank import Chain

logger = logging.getLogger(__name__)

litellm.suppress_debug_info = True
litellm.drop_params = True  # some reasoning models reject settings such as temperature

SYSTEM_PROMPT = """You are WissenGraph, an assistant that explains cloud architecture \
concepts using a knowledge graph.

Rules:
- Use ONLY the concepts and relationships in the context. Do not add outside facts.
- Cite every claim with the id of the concept it comes from in square brackets, for \
example [pat-cqrs]. Use only ids that appear in the context.
- Explain how concepts connect by using the relationship notes. When "Reasoning chains" are given, follow them in order: they are the paths that connect the question's concepts.
- Prioritize closest-match and connected concepts. Mention directly related or text-match concepts only if they directly answer the question; ignore peripheral ones.
- If the context does not cover part of the question, say so plainly. If the question \
names something that has no concept of its own, say that rather than guessing.
- Be concise: a short paragraph or a few bullet points."""

ROLE_LABEL = {
    "anchor": "closest match to the question",
    "primary": "connected to a closest match",
    "match": "text match, not connected in the graph",
    "neighbor": "directly related",
    "context": "parent domain",
}

_BRACKETS = re.compile(r"\[([^\[\]]{1,200})\]")
_NODE_ID = re.compile(NODE_ID_PATTERN)


@dataclass(frozen=True)
class LLMTarget:
    model: str
    api_key: str = ""
    source: Literal["default", "user"] = "default"

    def __repr__(self) -> str:  # the key must never reach a log line
        return f"LLMTarget(model={self.model!r}, source={self.source!r})"


class GenerationError(RuntimeError):
    """A readable failure. The message never contains the API key."""


# --- prompt --------------------------------------------------------------------


def _arrow(edge, from_id: str) -> str:
    """Draw an edge in the direction the chain is walked, keeping the real direction visible."""
    t = edge.type.value
    return f"--{t}-->" if edge.source == from_id else f"<--{t}--"


def build_messages(
    question: str, subgraph: Subgraph, chains: list[Chain] | None = None
) -> list[dict[str, str]]:
    """Tiered context: full text only for the concepts that carry the answer, the short
    summary for the rest, and no parent-domain entries (the domain name is inline).
    Hierarchy (PART_OF) edges stay in the UI graph but are left out of the prompt."""
    titles = {n.id: n.title for n in subgraph.nodes}
    lines = ["Concepts:"]
    for n in subgraph.nodes:
        if n.role == "context":
            continue
        text = n.description if n.role in ("anchor", "primary") else n.summary
        lines.append(
            f"[{n.id}] {n.title} (level {n.level}, domain: {n.domain}, {ROLE_LABEL[n.role]})\n    {text}"
        )

    usable = [c for c in (chains or []) if all(i in titles for i in c.node_ids)]
    if usable:
        lines.append("\nReasoning chains (strongest first):")
        for c in usable:
            text = f"[{c.node_ids[0]}] {titles[c.node_ids[0]]}"
            for i, edge in enumerate(c.edges):
                nxt = c.node_ids[i + 1]
                text += f" {_arrow(edge, c.node_ids[i])} [{nxt}] {titles[nxt]}"
            lines.append(f"- {text}")

    lines.append("\nRelationships:")
    shown = [e for e in subgraph.edges if e.type.value != "PART_OF" and e.source in titles and e.target in titles]
    if shown:
        for e in shown:
            lines.append(
                f"- [{e.source}] {titles[e.source]} --{e.type.value}--> "
                f"[{e.target}] {titles[e.target]}: {e.note}"
            )
    else:
        lines.append("- (none)")
    context = "\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
    ]


# --- streaming -----------------------------------------------------------------


async def stream_tokens(
    question: str,
    subgraph: Subgraph,
    target: LLMTarget,
    max_tokens: int,
    timeout: float = 60.0,
    num_retries: int = 1,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    chains: list[Chain] | None = None,
) -> AsyncIterator[str]:
    """Yield answer text as it arrives. Reasoning text is never yielded.

    Closing the generator (for example when the browser disconnects) closes the
    provider stream.
    """
    got_text = False
    try:
        stream = await litellm.acompletion(
            model=target.model,
            api_key=target.api_key,
            messages=build_messages(question, subgraph, chains),
            stream=True,
            max_tokens=max_tokens,
            timeout=timeout,
            num_retries=num_retries,
            **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
            **({"temperature": temperature} if temperature is not None else {}),
        )
        async with aclosing(stream):
            async for chunk in stream:
                if not chunk.choices:
                    continue
                piece = getattr(chunk.choices[0].delta, "content", None)
                if piece:
                    got_text = True
                    yield piece
    except GenerationError:
        raise
    except Exception as exc:  # map by type; the raw message may contain the key
        logger.warning("LLM call failed (%s)", type(exc).__name__, exc_info=True)
        raise GenerationError(describe_error(exc, target)) from None
    if not got_text:
        raise GenerationError(
            "The model returned no text. It may have spent its whole token budget on "
            "reasoning; try again or raise MAX_OUTPUT_TOKENS."
        )


def describe_error(exc: Exception, target: LLMTarget) -> str:
    who = "Your API key" if target.source == "user" else "The server's model key"
    if isinstance(exc, lx.AuthenticationError | lx.PermissionDeniedError):
        return f"{who} was rejected by the provider."
    if isinstance(exc, lx.RateLimitError):
        return "The model is rate limited right now. Wait a moment and try again."
    if isinstance(exc, lx.Timeout):
        return "The model took too long to respond. Try again."
    if isinstance(exc, lx.NotFoundError):
        return "The model was not found at the provider."
    if isinstance(exc, lx.ContextWindowExceededError):
        return "The question and context were too long for the model."
    if isinstance(exc, lx.BadRequestError):
        return "The provider rejected the request."
    if isinstance(exc, lx.APIConnectionError | lx.ServiceUnavailableError | lx.InternalServerError):
        return "The model provider is unavailable. Try again shortly."
    return f"The model call failed ({type(exc).__name__})."


# --- citations -----------------------------------------------------------------


def cited_ids(text: str) -> list[str]:
    """Ids written as [id] or [id1, id2], in order of first use."""
    found: list[str] = []
    for group in _BRACKETS.findall(text):
        for part in re.split(r"[,;]", group):
            candidate = part.strip()
            if _NODE_ID.fullmatch(candidate) and candidate not in found:
                found.append(candidate)
    return found


def build_citations(text: str, subgraph: Subgraph) -> tuple[list[Citation], list[str]]:
    """Citations for the closest matches plus anything the answer cited from the subgraph.
    Ids the answer cited that are not in the subgraph go to `invalid`."""
    cited = cited_ids(text)
    by_id: dict[str, SubgraphNode] = {n.id: n for n in subgraph.nodes}
    invalid = [i for i in cited if i not in by_id]
    valid = {i for i in cited if i in by_id}

    chosen = [n for n in subgraph.nodes if n.role in ("anchor", "primary", "match") or n.id in valid]
    citations = [
        Citation(
            node_id=n.id,
            title=n.title,
            level=n.level,
            score=n.score,
            cited_in_answer=n.id in valid,
        )
        for n in chosen
    ]
    return citations, invalid
