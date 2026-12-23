import json
import socket
import urllib.error
import urllib.request

import pytest

from meetingrec.capture.speaking import EXTENSION_ORIGIN, listen


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _snapshot(**changes):
    state = {
        "source": "x",
        "app": "Teams",
        "at": 1,
        "call": True,
        "people": ["Ann", "Bo"],
        "speaking": ["Ann"],
    }
    return json.dumps(state | changes).encode()


def _post(port, body, origin=EXTENSION_ORIGIN):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/speaking", body, {"Origin": origin})
    return urllib.request.urlopen(request, timeout=5).status


def test_snapshots_land_on_the_meeting_timeline(tmp_path):
    port, path, events = _free_port(), tmp_path / "speaking.jsonl", []
    with listen(path, 1000.0, events.append, port):
        for at in (1002_500, 1003_000):
            assert _post(port, _snapshot(at=at)) == 204
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0] == {"t": 2.5, "source": "x", "speaking": ["Ann"]}
    assert len(rows) == 2
    assert [e["event"] for e in events] == ["meeting-app", "speaker-names", "meeting-app"]
    assert events[0]["people"] == ["Ann", "Bo"]


@pytest.mark.parametrize(
    ("body", "origin", "status"),
    [
        (_snapshot(), "https://example.com", 403),
        (b"nonsense", EXTENSION_ORIGIN, 400),
        (_snapshot(speaking="Ann"), EXTENSION_ORIGIN, 400),
    ],
)
def test_refuses_other_senders_and_bad_snapshots(tmp_path, body, origin, status):
    port, path = _free_port(), tmp_path / "speaking.jsonl"
    with listen(path, 0.0, lambda _e: None, port), pytest.raises(urllib.error.HTTPError) as error:
        _post(port, body, origin)
    assert error.value.code == status and not path.exists()


def test_a_taken_port_only_warns(tmp_path):
    events = []
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with listen(tmp_path / "speaking.jsonl", 0.0, events.append, busy.getsockname()[1]):
            pass
    assert events[0]["kind"] == "speaker-names-off"
