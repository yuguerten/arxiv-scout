import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from app.config import Settings
from app.embeddings import build_embeddings


class FakeEndpoint(BaseHTTPRequestHandler):
    """Answers like an OpenAI-compatible server and keeps the request bodies."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.bodies.append(body)
        data = [
            {"object": "embedding", "index": i, "embedding": [1.0, 0.0, 0.0]}
            for i in range(len(body["input"]))
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        answer = {"object": "list", "data": data, "model": "m", "usage": usage}
        content = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def endpoint():
    """A server on this machine: no test may reach the real API."""

    server = HTTPServer(("127.0.0.1", 0), FakeEndpoint)
    server.bodies = []
    thread = Thread(target=server.serve_forever)
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def settings(server: HTTPServer, dimensions: int) -> Settings:
    return Settings(
        _env_file=None,
        embedding_api_key="test",
        embedding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
        embedding_dimensions=dimensions,
    )


async def test_sends_plain_text_in_batches(endpoint) -> None:
    texts = [f"text {i}" for i in range(70)]

    vectors = await build_embeddings(settings(endpoint, 3)).aembed_documents(texts)

    assert len(vectors) == 70
    assert [len(body["input"]) for body in endpoint.bodies] == [32, 32, 6]
    assert [text for body in endpoint.bodies for text in body["input"]] == texts
    assert all("dimensions" not in body for body in endpoint.bodies)


async def test_wrong_dimension_is_a_clear_error(endpoint) -> None:
    with pytest.raises(ValueError, match="3 dimensions, expected 1024"):
        await build_embeddings(settings(endpoint, 1024)).aembed_query("hello")


def test_missing_key_is_a_clear_error(monkeypatch) -> None:
    for name in ("LLM_API_KEY", "ALBERT_API_KEY", "EMBEDDING_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        build_embeddings(Settings(_env_file=None))
