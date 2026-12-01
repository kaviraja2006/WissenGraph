import asyncio

import check_setup


def run_offline(monkeypatch, settings):
    monkeypatch.setattr(check_setup, "get_settings", lambda: settings)
    check_setup.results.clear()
    return asyncio.run(check_setup.main(offline=True, run_llm=False))


def test_missing_credentials_fail_with_a_fix_for_each(blank_settings, monkeypatch, capsys):
    code = run_offline(monkeypatch, blank_settings)
    out = capsys.readouterr().out
    assert code == 1
    assert "AuraDB credentials missing" in out and "set NEO4J_URI" in out
    assert "embedding model or key missing" in out
    assert "no default answer model" in out  # a warning, not a failure
    levels = {what: level for level, what, _ in check_setup.results}
    assert levels["no default answer model"] == check_setup.WARN


def test_a_complete_offline_setup_passes_with_warnings_allowed(blank_settings, monkeypatch, capsys):
    from pydantic import SecretStr

    blank_settings.neo4j_uri, blank_settings.neo4j_username = "neo4j+s://x", "neo4j"
    blank_settings.neo4j_password = SecretStr("p")
    blank_settings.embedding_model, blank_settings.embedding_api_key = "m", SecretStr("k")
    code = run_offline(monkeypatch, blank_settings)
    out = capsys.readouterr().out
    assert "knowledge base valid" in out
    assert code == (0 if (check_setup.ROOT_DIR / ".env").exists() else 1)  # .env itself is checked on disk
