import pytest
from fastapi.testclient import TestClient

from src.rag.api import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["index_loaded"] is True
    assert body["n_chunks"] > 0


def test_search_endpoint_returns_results(client):
    response = client.get("/search", params={"q": "vpn connection issue"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "vpn connection issue"
    assert len(body["results"]) > 0
    assert body["results"][0]["doc_id"] == "it-001"


def test_search_endpoint_requires_nonempty_query(client):
    response = client.get("/search", params={"q": ""})
    assert response.status_code == 422


def test_search_endpoint_respects_top_k(client):
    response = client.get("/search", params={"q": "policy", "top_k": 2})
    assert len(response.json()["results"]) == 2


def test_ask_endpoint_returns_answer_and_citation(client):
    response = client.get("/ask", params={"q": "how do I set up two factor authentication"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] is not None
    assert body["citation"]["doc_id"] == "sec-002"


def test_ask_endpoint_rejects_invalid_top_k(client):
    response = client.get("/ask", params={"q": "test", "top_k": 100})
    assert response.status_code == 422
