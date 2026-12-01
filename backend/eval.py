"""Run the benchmark and write data/benchmark_results.json (served by GET /api/benchmark).

    python backend/eval.py                 retrieval and routing only (no answer-model calls)
    python backend/eval.py --with-llm      also generate answers: first-token and generation
                                           latency, and how many cited ids are not in the graph
    python backend/eval.py --hops 3        walk 3 hops instead of 2
    python backend/eval.py --with-llm --llm-concurrency 3   answer 3 questions at a time (keys with higher limits)

Retrieval makes one embedding call per question, and routing one per message that passes the
rule check, so a run uses roughly 50 embedding calls. `--with-llm` adds one answer-model call per
question on the server's default key. Expected answers in data/eval_questions.json were written
from the knowledge graph, not from retrieval output: with only 15 questions, anything tuned
against them overstates how well the system handles new questions.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from contextlib import aclosing
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import ROOT_DIR  # noqa: E402
from app.evaluation import (  # noqa: E402
    K,
    QuestionFileError,
    aggregate,
    load_questions,
    median,
    median_latency,
    score_question,
)
from app.kb import load_knowledge_base  # noqa: E402
from app.llm.embed import EmbeddingError  # noqa: E402
from app.llm.generate import GenerationError, LLMTarget, build_citations, stream_tokens  # noqa: E402
from app.pipeline import StageError, run_retrieval  # noqa: E402
from app.retrieval import router  # noqa: E402
from search import build_deps  # noqa: E402

QUESTIONS = ROOT_DIR / "data" / "eval_questions.json"
ROUTING = ROOT_DIR / "data" / "routing_cases.json"
RESULTS = ROOT_DIR / "data" / "benchmark_results.json"
PAUSE_SECONDS = 0.4  # between sequential retrieval calls, gentle on the embedding API's rate limit
ROUTING_CONCURRENCY = 5  # enough to be quick, few enough to avoid 429s


async def route_cases(deps) -> dict:
    """Routing accuracy over routing_cases.json, using the same checks as the live pipeline.
    Messages that need an embedding run a few at a time."""
    cases = json.loads(ROUTING.read_text(encoding="utf-8"))
    gate = asyncio.Semaphore(ROUTING_CONCURRENCY)

    async def route_one(case):
        message = case["message"]
        decision = router.check_rules(message)
        if decision is not None:
            return decision.route, decision.kind
        async with gate:
            vector = await deps.embedder.embed_query(message)
        hits = await deps.chroma.search(deps.embedder.model, vector, deps.settings.vector_top_k)
        sim = hits[0][1] if hits else None
        relevant = router.is_relevant(sim, bool(deps.index.title_match_ids(message)), deps.settings.relevance_threshold)
        return ("graph_rag" if relevant else "off_topic"), None

    outcomes = await asyncio.gather(*(route_one(c) for c in cases))
    wrong, blocked = [], []
    for case, (route, kind) in zip(cases, outcomes):
        ok = route == case["expected_route"] and ("expected_kind" not in case or kind == case["expected_kind"])
        if not ok:
            row = {"message": case["message"], "expected": case["expected_route"], "got": route}
            wrong.append(row)
            if case["expected_route"] == "graph_rag":  # an in-scope question that was turned away
                blocked.append(row)
    total = len(cases)
    return {
        "total": total,
        "correct": total - len(wrong),
        "accuracy": round((total - len(wrong)) / total, 3) if total else None,
        "wrongly_blocked": blocked,
        "failures": wrong,
    }


async def generate_answers(deps, questions, retrieved: dict, target: LLMTarget, concurrency: int = 1) -> dict:
    """Write an answer for each question from the subgraph already retrieved, so no embedding
    or graph query is repeated. Collects first-token and generation latency and citation validity.

    `concurrency` answers run at once. The default of 1 is the safe choice for free-tier keys;
    note that latencies measured while several answers share a connection are less clean."""
    s = deps.settings
    todo = [q for q in questions if retrieved[q.id].route == "graph_rag"]
    gate = asyncio.Semaphore(max(1, concurrency))

    async def answer_one(i: int, q) -> tuple[str, dict]:
        result = retrieved[q.id]
        parts: list[str] = []
        first_token_ms = None
        async with gate:
            started = time.perf_counter()
            try:
                async with aclosing(
                    stream_tokens(
                        q.question, result.subgraph, target, s.max_output_tokens, s.llm_timeout_seconds,
                        s.llm_num_retries, s.llm_reasoning_effort, s.llm_temperature, result.chains,
                    )
                ) as tokens:
                    async for piece in tokens:
                        if not parts:
                            first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                        parts.append(piece)
            except GenerationError as exc:
                return q.id, {"error": str(exc)}
            llm_ms = round((time.perf_counter() - started) * 1000, 1)
            citations, bad = build_citations("".join(parts), result.subgraph)
            outcome = {
                "invalid_citations": bad, "first_token_ms": first_token_ms, "llm_ms": llm_ms,
                "cited": sum(1 for c in citations if c.cited_in_answer) + len(bad),
            }
            if concurrency == 1 and i < len(todo) - 1:
                await asyncio.sleep(PAUSE_SECONDS)  # gentle on a strict rate limit
            return q.id, outcome

    outcomes = dict(await asyncio.gather(*(answer_one(i, q) for i, q in enumerate(todo))))
    ok = [v for v in outcomes.values() if "error" not in v]
    cited = sum(v["cited"] for v in ok)
    invalid = sum(len(v["invalid_citations"]) for v in ok)
    return {
        "model": target.model,
        "concurrency": max(1, concurrency),
        "answered": len(ok),
        "citations_total": cited,
        "invalid_citations": invalid,
        "invalid_citation_rate": round(invalid / cited, 3) if cited else None,
        "median_first_token_ms": median([v["first_token_ms"] for v in ok]),
        "median_llm_ms": median([v["llm_ms"] for v in ok]),
        "per_question": {k: ({"error": v["error"]} if "error" in v else {k2: v[k2] for k2 in ("invalid_citations", "first_token_ms", "llm_ms")}) for k, v in outcomes.items()},
    }


async def main(hops: int, with_llm: bool, llm_concurrency: int = 1) -> int:
    kb = load_knowledge_base()
    try:
        questions = load_questions(QUESTIONS, kb)
    except QuestionFileError as exc:
        print(f"eval_questions.json is invalid:\n{exc}", file=sys.stderr)
        return 2

    deps = build_deps()
    rows, telemetries, retrieved = [], [], {}
    try:
        print(f"Retrieval ({len(questions)} questions, {hops} hops)")
        for i, q in enumerate(questions):
            result = await run_retrieval(q.question, hops, deps)
            retrieved[q.id] = result
            if result.route != "graph_rag":
                row = score_question(q, type(result.subgraph)())  # nothing retrieved
                row["route"] = result.route
            else:
                row = score_question(q, result.subgraph)
                row["route"] = "graph_rag"
            row["anchors"] = [a.node_id for a in result.anchors]
            row["telemetry"] = result.telemetry.model_dump(exclude_none=True)
            telemetries.append(row["telemetry"])
            rows.append(row)
            mark = "ok  " if row["chain_complete"] and not row["missed_nodes"] else "miss"
            print(f"  {mark} {q.id}  P={row['precision']:.2f} R={row['recall']:.2f} edges {row['edges_found']}/{len(row['expected_edges'])}"
                  + (f"  missed: {', '.join(row['missed_nodes'])}" if row["missed_nodes"] else ""))
            if i < len(questions) - 1:
                await asyncio.sleep(PAUSE_SECONDS)

        print("Routing")
        routing = await route_cases(deps)
        print(f"  {routing['correct']}/{routing['total']} routed as expected; {len(routing['wrongly_blocked'])} in-scope questions wrongly turned away")

        llm = None
        if with_llm:
            s = deps.settings
            if not (s.default_llm_model and s.default_llm_api_key):
                print("--with-llm needs DEFAULT_LLM_MODEL and DEFAULT_LLM_API_KEY in .env", file=sys.stderr)
                return 2
            target = LLMTarget(s.default_llm_model, s.default_llm_api_key.get_secret_value(), "default")
            print("Generation (default model)")
            llm = await generate_answers(deps, questions, retrieved, target, llm_concurrency)
            print(f"  {llm['answered']}/{len(questions)} answered, invalid citation rate {llm['invalid_citation_rate']}")
    except (StageError, EmbeddingError) as exc:
        print(f"Run stopped: {getattr(exc, 'message', exc)}", file=sys.stderr)
        return 1
    finally:
        await deps.neo4j.close()
        await deps.embedder.aclose()

    summary = aggregate(rows)
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"k": K, "max_hops": hops, "with_llm": with_llm},
        "retrieval": summary,
        "latency_ms": median_latency(telemetries),
        "routing": routing,
        "llm": llm,
        "questions": rows,
    }
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nPrecision@{K} {summary['precision_at_5']} (ceiling {summary['max_precision_at_5']})  Recall@{K} {summary['recall_at_5']}")
    print(f"Multi-hop accuracy {summary['multi_hop_accuracy']} over {summary['multi_hop_questions']} chains; edge recall {summary['edge_recall']}")
    print(f"Median total latency {results['latency_ms']['total_ms']} ms")
    print(f"Wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hops", type=int, choices=(2, 3), default=2)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--llm-concurrency", type=int, default=1, metavar="N",
                        help="answers generated at once with --with-llm (default 1; raise only on a key with higher limits)")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.hops, args.with_llm, max(1, args.llm_concurrency))))
