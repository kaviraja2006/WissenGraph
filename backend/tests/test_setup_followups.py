import asyncio

import check_setup
from app.kb import load_knowledge_base
from app.retrieval.keyword import KnowledgeIndex


def test_adjacency_maps_match_a_full_scan_of_the_edges():
    kb = load_knowledge_base()
    index = KnowledgeIndex(kb)
    for node in kb.nodes:
        assert index.outgoing.get(node.id, []) == [e for e in kb.edges if e.source == node.id]
        assert index.incoming.get(node.id, []) == [e for e in kb.edges if e.target == node.id]
    assert index.outgoing.get("pat-does-not-exist", []) == []


def test_the_llm_probe_allows_reasoning_models_to_answer(blank_settings, monkeypatch):
    from pydantic import SecretStr

    blank_settings.default_llm_model = "openrouter/some-reasoning-model"
    blank_settings.default_llm_api_key = SecretStr("sk-key")
    seen = {}

    async def fake(**kwargs):
        seen.update(kwargs)

    import litellm

    monkeypatch.setattr(litellm, "acompletion", fake)
    (level, what, _), = asyncio.run(check_setup._check_llm(blank_settings))
    assert level == check_setup.PASS
    assert seen["drop_params"] is True and seen["max_tokens"] >= 16


def test_service_checks_run_together_and_print_in_a_fixed_order(blank_settings, monkeypatch, capsys):
    active, peak = 0, 0

    def job(name):
        async def run(*a, **k):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.05 if name == "slow" else 0.01)
            active -= 1
            return [(check_setup.PASS, name, "")]

        return run

    monkeypatch.setattr(check_setup, "_check_neo4j", job("slow"))
    monkeypatch.setattr(check_setup, "_check_chroma", job("fast"))
    monkeypatch.setattr(check_setup, "_check_embedding", job("fast2"))
    groups = {"neo4j": True, "embedding": True, "llm": False}
    asyncio.run(check_setup.check_services(blank_settings, None, groups, run_llm=False))
    assert peak == 3  # all three at once
    order = [line.split("] ")[1] for line in capsys.readouterr().out.splitlines() if line.startswith("[")]
    assert order == ["slow", "fast", "fast2"]  # not the order they finished in
