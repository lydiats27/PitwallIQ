from fastapi.testclient import TestClient
from app.api import main

client = TestClient(main.app)


def test_out_of_range_skips_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM should not be called")
    monkeypatch.setattr(main, "ask_llm", boom)

    r = client.post("/chat", json={"question": "Who won the 2030 championship?"})
    assert r.status_code == 200
    assert r.json()["used_llm"] is False


def test_llm_receives_verified_facts(monkeypatch):
    captured = {}

    def fake(question, facts):
        captured["facts"] = facts
        return "stub answer"
    monkeypatch.setattr(main, "ask_llm", fake)

    r = client.post("/chat", json={"question": "Tell me about Ayrton Senna"})
    assert r.json()["answer"] == "stub answer"
    assert "41 wins" in " ".join(captured["facts"])


def test_short_question_rejected():
    assert client.post("/chat", json={"question": "hi"}).status_code == 422