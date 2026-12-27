"""The observation page: renders events and serves them over HTTP."""

import json
import urllib.error
import urllib.request

from arax.agent import AraxAgent
from arax.web import render_page, serve


def make_agent(tmp_path):
    agent = AraxAgent(home=str(tmp_path), environ={"NVIDIA_API_KEY": "nvapi-test"})
    agent.events.append("tool.result", tool="now", ok=True)
    agent.events.append("tool.error", tool="write_file", error="needs approval")
    return agent


def test_page_renders_status_and_events(tmp_path):
    page = render_page(make_agent(tmp_path))
    assert "<title>Arax" in page
    assert "tool.result" in page and "tool.error" in page
    assert "Waiting approval" in page and "Audit chain" in page
    assert "NVIDIA_API_KEY" not in page  # no secrets on the page


def test_page_escapes_event_text(tmp_path):
    agent = make_agent(tmp_path)
    agent.events.append("note", text="<script>alert(1)</script>")
    page = render_page(agent)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_server_endpoints(tmp_path):
    agent = make_agent(tmp_path)
    server = serve(agent, host="127.0.0.1", port=0, block=False)
    port = server.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert resp.status == 200 and "Arax" in body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events.json", timeout=5) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        assert any(row["kind"] == "tool.result" for row in rows)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status.json", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["version"] == "0.1.0"
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=5)
            raise AssertionError("404 expected")
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()
