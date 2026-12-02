"""Answer feedback (👍/👎 -> LangSmith). LangSmith and the agent graph are faked."""
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app import chat, feedback, rate_limit, tracing
from app.main import app
from app.rate_limit import RateLimiter
from app.users import USERS


class FakeGraph:
    async def astream(self, state, config=None, stream_mode=None):
        self.config = config
        yield {"type": "token", "text": "hello"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=100, refill_per_minute=60))
    graph = FakeGraph()
    monkeypatch.setattr(chat, "get_graph", lambda: graph)
    monkeypatch.setattr(tracing, "enabled", lambda: True)
    sent = []
    monkeypatch.setattr(feedback, "_send", lambda *args: sent.append(args))
    c = TestClient(app)
    c.sent, c.graph = sent, graph
    return c


def login(client, email="viewer@assistant.example", password="Viewer123!"):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def done_event(client, headers):
    text = client.post("/chat", json={"message": "hi"}, headers=headers).text
    blocks = [b for b in text.strip().split("\n\n") if b.startswith("event: done")]
    return json.loads(blocks[0].split("data: ", 1)[1])


def test_done_event_carries_run_id_and_token_used_for_the_trace(client):
    done = done_event(client, login(client))
    assert client.graph.config["run_id"] == done["run_id"]  # the trace's root run
    assert len(done["feedback_token"]) == 64


def test_no_feedback_fields_when_tracing_is_off(client, monkeypatch):
    monkeypatch.setattr(tracing, "enabled", lambda: False)
    assert "run_id" not in done_event(client, login(client))


def test_feedback_is_recorded(client):
    headers = login(client)
    done = done_event(client, headers)
    r = client.post("/chat/feedback", headers=headers, json={
        "run_id": done["run_id"], "feedback_token": done["feedback_token"], "score": 0,
        "comment": "  wrong runbook, ask jane@mahawelibank.example  "})
    assert r.status_code == 202 and r.json() == {"status": "recorded", "score": 0}
    [(run_id, fid, score, comment)] = client.sent
    assert run_id == done["run_id"] and score == 0
    assert comment == "wrong runbook, ask [EMAIL]"  # trimmed and redacted before LangSmith


def test_cannot_rate_someone_elses_answer(client):
    done = done_event(client, login(client))  # the viewer's answer
    analyst = login(client, "analyst@assistant.example", "Analyst123!")
    r = client.post("/chat/feedback", headers=analyst, json={
        "run_id": done["run_id"], "feedback_token": done["feedback_token"], "score": 1})
    assert r.status_code == 403 and client.sent == []


def test_token_is_bound_to_the_run(client):
    headers = login(client)
    done = done_event(client, headers)
    r = client.post("/chat/feedback", headers=headers, json={
        "run_id": str(uuid.uuid4()), "feedback_token": done["feedback_token"], "score": 1})
    assert r.status_code == 403


def test_langsmith_failure_is_a_safe_503(client, monkeypatch):
    def boom(*args):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(feedback, "_send", boom)
    headers = login(client)
    done = done_event(client, headers)
    r = client.post("/chat/feedback", headers=headers, json={
        "run_id": done["run_id"], "feedback_token": done["feedback_token"], "score": 1})
    assert r.status_code == 503 and r.json()["detail"] == feedback.FeedbackUnavailableError.public_message
    assert "secret" not in r.text


def test_tracing_off_explains_why(client, monkeypatch):
    headers = login(client)
    done = done_event(client, headers)
    monkeypatch.setattr(tracing, "enabled", lambda: False)
    r = client.post("/chat/feedback", headers=headers, json={
        "run_id": done["run_id"], "feedback_token": done["feedback_token"], "score": 1})
    assert r.status_code == 503 and "tracing" in r.json()["detail"]


@pytest.mark.parametrize("body", [
    {"score": 2}, {"score": 1, "comment": "x" * 1001}, {"score": 1, "feedback_token": "short"},
])
def test_invalid_feedback_is_rejected(client, body):
    headers = login(client)
    done = done_event(client, headers)
    payload = {"run_id": done["run_id"], "feedback_token": done["feedback_token"], **body}
    assert client.post("/chat/feedback", headers=headers, json=payload).status_code == 422


def test_requires_login(client):
    assert client.post("/chat/feedback", json={}).status_code == 401


def test_same_user_and_answer_get_the_same_feedback_id():
    viewer = USERS["viewer@assistant.example"]
    analyst = USERS["analyst@assistant.example"]
    run = str(uuid.uuid4())
    assert feedback.feedback_id(viewer, run) == feedback.feedback_id(viewer, run)  # re-vote updates
    assert feedback.feedback_id(viewer, run) != feedback.feedback_id(analyst, run)
