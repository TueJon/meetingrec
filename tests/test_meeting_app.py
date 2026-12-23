import json
from pathlib import Path

from meetingrec.capture.speaking import EXTENSION_ORIGIN, PORT
from meetingrec.meeting_app import load_turns, name_speakers
from meetingrec.model import Segment, SpeakerInfo, Transcript, Word
from meetingrec.session import SPEAKING_FILE, MeetingMeta, Session

EXTENSION = Path(__file__).parents[1] / "extension"


def _session(tmp_path, *rows):
    lines = [json.dumps({"t": t, "source": source, "speaking": names}) for t, source, names in rows]
    (tmp_path / SPEAKING_FILE).write_text("\n".join(lines))
    return Session(tmp_path, MeetingMeta("m", "2026-01-01T10:00:00+01:00"))


def _segment(start, end, speaker=None, track="system"):
    words = [Word(t, t + 1, f"w{t}") for t in range(start, end)]
    return Segment(start, end, " ".join(w.text for w in words), track, speaker, words)


def _clusters(*labels):
    return {label: SpeakerInfo(label) for label in labels}


def test_turns_join_repeated_states_and_end_when_the_extension_goes_silent(tmp_path):
    session = _session(tmp_path, (0, "a", ["Ann"]), (5, "a", ["Ann"]), (8, "a", []), (20, "a", ["Bo"]))
    assert [(t.start, t.end, t.speaker) for t in load_turns(session)] == [(0, 8, "Ann"), (20, 32, "Bo")]


def test_two_teams_windows_do_not_cut_each_other_off(tmp_path):
    session = _session(tmp_path, (0, "a", ["Ann"]), (1, "b", []), (6, "a", []))
    assert [(t.start, t.end) for t in load_turns(session)] == [(0, 6)]


def test_a_lingering_indicator_does_not_take_the_next_speakers_words(tmp_path):
    rows = [
        (0, "a", ["Ann"]),
        (5, "a", ["Ann", "Bo"]),
        (8, "a", ["Bo"]),
        (15, "a", ["Bo", "Cy"]),
        (16, "a", ["Bo"]),
    ]
    turns = load_turns(_session(tmp_path, *rows, (20, "a", [])))
    assert [(t.start, t.end, t.speaker) for t in turns] == [(0, 5, "Ann"), (5, 20, "Bo"), (15, 16, "Cy")]


def test_labels_the_transcript_without_voice_clusters(tmp_path):
    session = _session(tmp_path, (0, "a", ["Ann"]), (4, "a", ["Bo"]), (8, "a", []))
    transcript = Transcript("en", [_segment(0, 8), _segment(30, 33), _segment(2, 4, "self", "mic")])
    name_speakers(session, transcript)
    assert [(s.track, s.start, s.speaker) for s in transcript.segments] == [
        ("system", 0, "Ann"),
        ("mic", 2, "self"),
        ("system", 4, "Bo"),
        ("system", 30, None),
    ]
    assert transcript.speakers["Bo"].source == "meeting-app"


def test_names_clusters_but_keeps_voiceprints_and_unclear_ones(tmp_path):
    session = _session(
        tmp_path, (0, "a", ["Ann"]), (10, "a", ["Bo"]), (20, "a", ["Ann", "Bo"]), (30, "a", [])
    )
    transcript = Transcript(
        "en",
        [_segment(0, 9, "S0"), _segment(10, 19, "S1"), _segment(20, 29, "S2")],
        _clusters("S0", "S1", "S2"),
        diarization_model="m",
    )
    transcript.speakers["S1"] = SpeakerInfo("S1", name="Robert", source="voiceprint")
    name_speakers(session, transcript)
    assert [transcript.speakers[s].name for s in ("S0", "S1", "S2")] == ["Ann", "Robert", None]


def test_voices_sharing_a_room_device_stay_apart(tmp_path):
    session = _session(tmp_path, (0, "a", ["Studio"]), (10, "a", ["Studio"]), (20, "a", []))
    transcript = Transcript(
        "en", [_segment(0, 10, "S0"), _segment(11, 16, "S1")], _clusters("S0", "S1"), diarization_model="m"
    )
    name_speakers(session, transcript)
    assert [transcript.speakers[s].name for s in ("S0", "S1")] == ["Studio", "Studio (2)"]


def test_no_speaking_file_changes_nothing(tmp_path):
    transcript = Transcript("en", [_segment(0, 3)])
    name_speakers(Session(tmp_path, MeetingMeta("m", "2026-01-01T10:00:00+01:00")), transcript)
    assert transcript.segments[0].speaker is None and not transcript.speakers


def test_extension_matches_the_listener():
    import base64
    import hashlib

    manifest = json.loads((EXTENSION / "manifest.json").read_text())
    digest = hashlib.sha256(base64.b64decode(manifest["key"])).hexdigest()[:32]
    assert "chrome-extension://" + "".join(chr(ord("a") + int(c, 16)) for c in digest) == EXTENSION_ORIGIN
    assert f"http://127.0.0.1:{PORT}/speaking" in (EXTENSION / "background.js").read_text()
