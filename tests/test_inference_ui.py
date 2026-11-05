"""The local page of prenorm-inference --ui, served with a stand-in session (no model is loaded)."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from prenorm_probe.inference_ui import make_handler


class FakeSession:
    model = None
    stop = threading.Event()
    busy = threading.Lock()

    def state(self):
        return {"device": "cpu", "dtype": "float32", "loaded": None, "free_gb": 1.0, "models": []}


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeSession()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def test_page_and_state(server):
    page = urllib.request.urlopen(server + "/").read().decode()
    assert "<title>Local inference</title>" in page
    assert json.loads(urllib.request.urlopen(server + "/api/state").read())["device"] == "cpu"


def test_generate_without_a_model_is_refused_and_stop_always_answers(server):
    req = urllib.request.Request(server + "/api/generate", data=b'{"prompt": "x"}', method="POST")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req)
    assert err.value.code == 400
    stop = urllib.request.Request(server + "/api/stop", data=b"", method="POST")
    assert json.loads(urllib.request.urlopen(stop).read())["ok"]
