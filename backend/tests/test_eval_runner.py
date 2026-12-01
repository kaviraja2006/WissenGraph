import asyncio
from types import SimpleNamespace

import eval as eval_script  # backend/eval.py, the benchmark runner
from app.evaluation import Question
from app.models import Subgraph


# --- eval.py --with-llm concurrency ----------------------------------------------------------


def make_run(monkeypatch, n=6):
    questions = [Question(f"q{i}", "?", ("pat-a",), ()) for i in range(n)]
    retrieved = {q.id: SimpleNamespace(route="graph_rag", subgraph=Subgraph(), chains=[]) for q in questions}
    deps = SimpleNamespace(settings=SimpleNamespace(
        max_output_tokens=10, llm_timeout_seconds=5, llm_num_retries=0, llm_reasoning_effort=None, llm_temperature=None,
    ))
    state = {"active": 0, "peak": 0}

    async def fake_stream(question, subgraph, target, *a, **k):
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(0.02)
        state["active"] -= 1
        yield "answer [pat-ghost]"

    monkeypatch.setattr(eval_script, "stream_tokens", fake_stream)
    monkeypatch.setattr(eval_script, "PAUSE_SECONDS", 0)
    target = SimpleNamespace(model="m")
    return questions, retrieved, deps, target, state


def test_answers_run_one_at_a_time_by_default(monkeypatch):
    questions, retrieved, deps, target, state = make_run(monkeypatch)
    out = asyncio.run(eval_script.generate_answers(deps, questions, retrieved, target))
    assert state["peak"] == 1
    assert out["answered"] == 6 and out["concurrency"] == 1
    assert out["invalid_citations"] == 6 and out["invalid_citation_rate"] == 1.0


def test_a_concurrency_limit_is_respected_and_results_cover_every_question(monkeypatch):
    questions, retrieved, deps, target, state = make_run(monkeypatch)
    out = asyncio.run(eval_script.generate_answers(deps, questions, retrieved, target, concurrency=3))
    assert state["peak"] == 3
    assert sorted(out["per_question"]) == [q.id for q in questions]
    assert out["answered"] == 6


def test_one_failed_answer_does_not_sink_the_run(monkeypatch):
    questions, retrieved, deps, target, _ = make_run(monkeypatch, n=3)
    calls = {"n": 0}

    async def flaky(question, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise eval_script.GenerationError("provider down")
        yield "ok"

    monkeypatch.setattr(eval_script, "stream_tokens", flaky)
    out = asyncio.run(eval_script.generate_answers(deps, questions, retrieved, target, concurrency=1))
    assert out["answered"] == 2
    assert [k for k, v in out["per_question"].items() if "error" in v] == ["q1"]
