import json

import httpx
import pytest

from researchhub import assistant
from researchhub.assistant import NOT_FOUND, Assistant, check_citations
from test_api import account, api, pytestmark  # noqa: F401  (same test server, never the real accounts)

QUESTION = "What are the main methods for detecting communities in networks?"


@pytest.fixture
def model(api, monkeypatch):
    """A fake language model: set reply to a text or a status code. Keeps what was sent."""
    class Fake:
        reply, sent = "", []

        def __call__(self, request):
            self.sent.append((request.headers, json.loads(request.content)))
            if isinstance(self.reply, int):
                return httpx.Response(self.reply)
            return httpx.Response(200, json={"choices": [{"message": {"content": self.reply}}]})
    fake = Fake()
    fake.sent = []
    monkeypatch.setattr(assistant, "settings", lambda: {"key": "secret-key", "url": "https://model.test/v1", "model": "m"})
    monkeypatch.setattr(api.app.state.assistant, "client", httpx.Client(transport=httpx.MockTransport(fake)))
    api.app.state.asked.clear()
    return fake


def test_citations_must_point_to_a_given_paper():
    assert check_citations("Good [1]. Invented [9]. No source. Two [2, 3].", 5) == "Good [1]. Two [2][3]."
    assert check_citations("After the stop. [2] Next one. [1][4]", 5) == "After the stop [2]. Next one [1][4]."
    assert check_citations("Other style 【3†source】.", 5) == "Other style [3]."
    assert check_citations("Nothing cited.", 5) == check_citations("Wrong [0].", 5) == ""


def test_settings_come_from_the_env_file_unless_already_set(tmp_path, monkeypatch):
    for name in ("LLM_API_KEY", "LLM_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(assistant.config, "ROOT", tmp_path)
    assert assistant.settings() == {"key": "", "url": assistant.URL, "model": assistant.MODEL}
    (tmp_path / ".env").write_text('# LLM_MODEL=no\nLLM_API_KEY="abc"\nLLM_URL=https://x.test/v1/\n')
    assert assistant.settings() == {"key": "abc", "url": "https://x.test/v1", "model": assistant.MODEL}
    monkeypatch.setenv("LLM_API_KEY", "other")
    assert assistant.settings()["key"] == "other"


def test_written_answer(api, model):
    h = account(api, "asker")
    model.reply = "Modularity is common [1]. This has no source. Another idea [7]."
    r = api.post("/api/ask", headers=h, json={"question": QUESTION}).json()
    assert r["mode"] == "written" and r["text"] == "Modularity is common [1]." and len({p["id"] for p in r["papers"]}) == 5
    assert "communit" in " ".join(p["title"] for p in r["papers"]).lower()
    headers, body = model.sent[0]
    sent = json.dumps(body)
    assert headers["authorization"] == "Bearer secret-key" and QUESTION in sent and r["papers"][0]["title"] in body["messages"][1]["content"]
    assert "asker" not in sent.lower()          # nothing about the person leaves the computer


@pytest.mark.parametrize("reply", [429, 500, "An answer without any source.", ""])
def test_passages_are_copied_when_the_model_cannot_be_used(api, model, reply):
    model.reply = reply
    a = api.app.state.assistant.ask(QUESTION)
    assert a.mode == "passages" and 1 <= len(a.passages) <= 3
    helper = api.app.state.assistant
    assert all(p["text"] in helper.short(a.papers[p["paper"] - 1]) for p in a.passages)


def test_absent_subject_and_unanswered_question(api, model):
    a = api.app.state.assistant.ask("How do I change a car tyre?")
    assert a.mode == "not_found" and not a.papers and not model.sent       # the model is not even called
    model.reply = NOT_FOUND
    a = api.app.state.assistant.ask(QUESTION)
    assert a.mode == "not_found" and len(a.papers) == 5


def test_ask_needs_login_a_valid_question_and_patience(api, model):
    assert api.get("/api/ask").status_code == api.post("/api/ask", json={"question": QUESTION}).status_code == 401
    h = account(api, "curious")
    assert set(api.get("/api/ask", headers=h).json()) == {"external"}
    for bad in ("", "  a ", "x" * 301):
        assert api.post("/api/ask", headers=h, json={"question": bad}).status_code == 422
    codes = [api.post("/api/ask", headers=h, json={"question": "How do I change a car tyre?"}).status_code for _ in range(7)]
    assert codes == [200] * 6 + [429]
