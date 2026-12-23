"""Speaker names from the meeting app: `speaking.jsonl` applied to the call-audio track.

With pyannote clusters, each unnamed cluster gets the name shown while it spoke. Without
them, the app's own speaking times label the transcript directly.
"""

from __future__ import annotations

import json
from collections import defaultdict

import click

from .diarize import SpeakerTurn, assign_segment
from .model import Segment, SpeakerInfo, Transcript
from .session import SPEAKING_FILE, Session

# The extension repeats its state every 5 s. After a longer silence the state is unknown.
STALE_SECONDS = 12.0
# How far the app's indicator may be from the words it belongs to.
REACH_SECONDS = 1.5
# A cluster takes a name only if it was shown for this long and for this share of the named time.
MIN_NAMED_SECONDS = 2.0
MIN_SHARE = 0.6


def load_turns(session: Session) -> list[SpeakerTurn]:
    path = session.path(SPEAKING_FILE)
    if not path.exists():
        return []
    by_source: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        by_source[row["source"]].append(row)
    turns = [turn for rows in by_source.values() for turn in _turns(rows)]
    return _hand_over(sorted(turns, key=lambda t: t.start))


def _turns(rows: list[dict]) -> list[SpeakerTurn]:
    rows = sorted(rows, key=lambda r: r["t"])
    followers = [r["t"] for r in rows[1:]] + [float("inf")]
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, following in zip(rows, followers, strict=True):
        start, end = row["t"], min(following, row["t"] + STALE_SECONDS)
        for name in row["speaking"]:
            if spans[name] and spans[name][-1][1] == start:
                start_before, _ = spans[name].pop()
                spans[name].append((start_before, end))
            else:
                spans[name].append((start, end))
    return [SpeakerTurn(start, end, name) for name, pairs in spans.items() for start, end in pairs]


def _hand_over(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    """End a turn where the next speaker takes over: Teams shows the last speaker for up to 3 s
    after they stopped. Someone heard during a longer turn does not end it."""
    out = []
    for i, turn in enumerate(turns):
        takeovers = [
            t.start for t in turns[i + 1 :] if t.speaker != turn.speaker and t.start < turn.end < t.end
        ]
        end = min(takeovers, default=turn.end)
        if end > turn.start:
            out.append(SpeakerTurn(turn.start, end, turn.speaker))
    return out


def _label_directly(transcript: Transcript, turns: list[SpeakerTurn]) -> None:
    segments: list[Segment] = []
    for seg in transcript.segments:
        near = [t for t in turns if t.start < seg.end + REACH_SECONDS and t.end > seg.start - REACH_SECONDS]
        segments += assign_segment(seg, near) if seg.track == "system" and near else [seg]
    transcript.segments = sorted(segments, key=lambda s: s.start)
    for name in sorted({s.speaker for s in segments if s.track == "system" and s.speaker}):
        transcript.speakers[name] = SpeakerInfo(label=name, name=name, source="meeting-app")


def _shown_seconds(segments: list[Segment], turns: list[SpeakerTurn]) -> dict[str, float]:
    seconds: dict[str, float] = defaultdict(float)
    for seg in segments:
        for turn in turns:
            seconds[turn.speaker] += max(0.0, min(seg.end, turn.end) - max(seg.start, turn.start))
    return seconds


def _name_clusters(transcript: Transcript, turns: list[SpeakerTurn]) -> None:
    clusters: dict[str, list[Segment]] = defaultdict(list)
    for seg in transcript.segments:
        if seg.track == "system" and seg.speaker and transcript.speakers[seg.speaker].name is None:
            clusters[seg.speaker].append(seg)
    found = []
    for label, segments in clusters.items():
        shown = _shown_seconds(segments, turns)
        if not shown:
            continue
        name = max(shown, key=shown.__getitem__)
        if shown[name] >= MIN_NAMED_SECONDS and shown[name] >= MIN_SHARE * sum(shown.values()):
            found.append((shown[name], label, name))
    taken = {info.name for info in transcript.speakers.values()}
    for _, label, name in sorted(found, reverse=True):
        # Several voices behind one name: people sharing a meeting-room device.
        unique, n = name, 2
        while unique in taken:
            unique, n = f"{name} ({n})", n + 1
        taken.add(unique)
        transcript.speakers[label].name = unique
        transcript.speakers[label].source = "meeting-app"


def name_speakers(session: Session, transcript: Transcript) -> None:
    turns = load_turns(session)
    if not turns:
        return
    if any(s.track == "system" and s.speaker for s in transcript.segments):
        _name_clusters(transcript, turns)
    else:
        _label_directly(transcript, turns)
    names = sorted(i.name for i in transcript.speakers.values() if i.source == "meeting-app" and i.name)
    click.echo(f"[speakers] from the meeting app: {', '.join(names) or 'no match'}")
