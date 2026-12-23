"""What the recorder window decides, without GTK: the saved setup, re-finding last time's call
app and window, ranking call candidates, and the CLI arguments. Stdlib only, so the window
(system Python) and the tests (venv) both import it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

CLI = json.loads(os.environ.get("MEETINGREC_CMD", '["meetingrec"]'))
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "meetingrec" / "config.toml"
STATE = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "meetingrec" / "gui.json"
METER_FLOOR_DB = -60.0
MIC_SIGNAL_WAIT = 4.0
CALL_SIGNAL_WAIT = 12.0
SAMPLE_TIMEOUT = 3.0
# The extension repeats its state every 5 s while it sees a call.
MEETING_APP_WAIT = 12.0
# What helps when a call is found but nobody in it.
PEOPLE_HINTS = {"Zoom": "open the participants list"}


@dataclass
class AudioSignal:
    started: float
    wait: float = MIC_SIGNAL_WAIT
    last_sample: float | None = None
    last_signal: float | None = None

    def update(self, peak: float, now: float) -> None:
        self.last_sample = now
        if peak > METER_FLOOR_DB:
            self.last_signal = now

    def status(self, now: float) -> str:
        if self.last_sample is not None and now - self.last_sample > SAMPLE_TIMEOUT:
            return "stalled"
        if self.last_signal is not None and now - self.last_signal <= self.wait:
            return "active"
        if now - self.started < self.wait:
            return "waiting"
        return "silent" if self.last_sample is not None else "stalled"


@dataclass
class MeetingView:
    """What the browser extension reports about the call, as one line for the window."""

    started: float
    app: str = ""  # Teams, Google Meet, Zoom or Slack once a call was seen
    named: bool = False  # somebody was recognized as speaking
    seen: dict[str, tuple[float, dict]] = field(default_factory=dict)  # latest state per browser window

    def update(self, event: dict, now: float) -> None:
        self.app = event["app"]
        self.named = self.named or bool(event["speaking"])
        if event["call"]:
            self.seen[event["source"]] = (now, event)
        else:
            self.seen.pop(event["source"], None)

    def status(self, now: float) -> tuple[str, str]:
        """(waiting | ok | problem, text)"""
        fresh = [event for at, event in self.seen.values() if now - at <= MEETING_APP_WAIT]
        if not fresh:
            if self.seen:
                return "problem", f"Lost contact with {self.app} · names are missing from here on"
            if self.app:
                return "waiting", f"{self.app} call ended"
            if now - self.started < MEETING_APP_WAIT:
                return "waiting", "Looking for a call in the browser …"
            return "problem", "No call seen in the browser · if you are in one, reload its page"
        people = sorted({name for event in fresh for name in event["people"]})
        speaking = sorted({name for event in fresh for name in event["speaking"]})
        if not people:
            hint = PEOPLE_HINTS.get(self.app, "are you alone in it?")
            return "problem", f"{self.app} call found, but nobody else is visible · {hint}"
        if not self.named:
            return "waiting", f"{self.app} call found · sees {', '.join(people)} · nobody spoke yet"
        now_speaking = f"{', '.join(speaking)} speaking" if speaking else "nobody speaking"
        return "ok", f"{self.app} speaker names work · {now_speaking} · sees {', '.join(people)}"


@dataclass
class Setup:
    title: str = "meeting"
    room: bool = False
    hybrid: bool = False
    app_pid: int | None = None  # call audio: the window's process; None = whole system mix
    app_binary: str = ""
    app_title: str = ""
    mic: str = ""  # "" = system default
    screen: str = "off"  # off | window | monitor
    window_id: int | None = None
    window_title: str = ""
    monitor: str = ""
    process: bool = True
    fast: bool = False
    asr: str = "local"  # local | gemini
    live: bool = False
    hints_in: str = ""  # knowledge base for live hints; "" = config default

    def argv(self) -> list[str]:
        argv = [*CLI, "full" if self.process else "record", self.title or "meeting", "--events"]
        if self.process and self.asr == "gemini":
            argv += ["--asr", "gemini"]
        elif self.process and self.fast:
            argv.append("--fast")
        if self.room:
            argv.append("--room")
        elif self.app_pid:
            argv += ["--app", str(self.app_pid)]
        if self.hybrid:
            argv.append("--hybrid")
        if self.mic:
            argv += ["--mic", self.mic]
        if self.screen != "off":
            argv += ["--screen", self.screen]
            if self.screen == "window" and self.window_id:
                argv += ["--window-id", str(self.window_id)]
            if self.screen == "monitor" and self.monitor:
                argv += ["--monitor", self.monitor]
        if self.live:
            argv.append("--live")
            if self.hints_in:
                argv += ["--hints-in", self.hints_in]
        return argv

    def describe(self) -> str:
        if self.room:
            audio = "In the room: microphone only"
        elif self.app_pid:
            audio = f"Call audio from {short(self.app_title) or self.app_binary}"
        else:
            audio = "Microphone and all system audio"
        if self.hybrid:
            audio = f"Hybrid meeting · room mic + {'call app' if self.app_pid else 'system audio'}"
        screen = {
            "off": "no screen",
            "window": "the call window"
            if self.window_title and self.window_title == self.app_title
            else f"window “{short(self.window_title)}”",
            "monitor": f"monitor {self.monitor}",
        }[self.screen]
        after = "transcript and summary afterwards" if self.process else "recording only"
        if self.process and self.asr == "gemini":
            after += " (Gemini cloud)"
        live = f" · live hints from {Path(self.hints_in).name or 'config'}" if self.live else ""
        return f"{audio} · {screen}{live} · {after}"


AGENT_FILES = (
    ("summary.md", "the minutes: decisions, action items, open questions"),
    ("transcript.md", "the full transcript with speakers and timestamps, the source of truth"),
    ("notes.md", "my own notes, authoritative on names, owners and dates"),
    ("frames", "screen keyframes"),
    ("recording.mkv", "the recording"),
    ("screen.mkv", "the screen recording"),
)


def agent_prompt(title: str, folder: Path) -> str:
    """A prompt to paste into a coding agent so it picks up this meeting from its files."""
    files = [f"- {folder / name}: {what}" for name, what in AGENT_FILES if (folder / name).exists()]
    return "\n".join(
        [
            f"Meeting “{title}”, recorded in {folder}:",
            *files,
            "Read summary.md first and check details in transcript.md.",
        ]
    )


def knowledge_bases(config: Path = CONFIG) -> list[str]:
    """Folders the live hint model may research in: `[live] workdirs` and `workdir` from the config."""
    try:
        live = tomllib.loads(config.read_text()).get("live", {})
    except (OSError, ValueError):
        return []
    folders = [*live.get("workdirs", []), *([live["workdir"]] if live.get("workdir") else [])]
    found = [str(Path(f).expanduser()) for f in folders]
    return [f for f in dict.fromkeys(found) if Path(f).is_dir()]


def selected_mic(mic: str, mics: list[dict]) -> dict | None:
    return next((m for m in mics if (m["name"] == mic if mic else m.get("default"))), None)


def mic_name(mic: str, mics: list[dict]) -> str:
    chosen = selected_mic(mic, mics)
    return chosen["description"] if chosen else mic or "System default"


def room_mic(mics: list[dict]) -> str:
    internal = [m for m in mics if m.get("internal")]
    chosen = next((m for m in internal if not m.get("muted")), internal[0] if internal else None)
    return chosen["name"] if chosen else ""


def short(title: str) -> str:
    """ "Microsoft Teams (PWA) - Chat | …" -> "Microsoft Teams (PWA)"."""
    return re.split(r" [-|·—] ", title, maxsplit=1)[0][:48]


def load_setup() -> Setup:
    try:
        return Setup(**{**asdict(Setup()), **json.loads(STATE.read_text())})
    except (OSError, ValueError, TypeError):
        return Setup()


def save_setup(setup: Setup) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(asdict(setup), indent=2) + "\n")


def fetch_targets() -> dict:
    out = subprocess.run([*CLI, "targets", "--json"], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "meetingrec targets failed")
    return json.loads(out.stdout)


def refresh_for_today(setup: Setup, targets: dict) -> tuple[Setup, list[str]]:
    """Re-find the last call window and screen target: PIDs and window IDs change between runs."""
    notes = []
    windows = [w for w in targets["windows"] if w["pid"] != os.getpid()]
    if not setup.room and setup.app_binary:
        same_app = [w for w in windows if w["binary"] == setup.app_binary]
        best = next((w for w in same_app if w["title"] == setup.app_title), None)
        best = best or next((w for w in same_app if w["audio"]), None) or (same_app[0] if same_app else None)
        windowless = next((a for a in targets["apps"] if a["binary"] == setup.app_binary and a["pid"]), None)
        if best or windowless:
            setup.app_pid = (best or windowless)["pid"]
        else:
            setup.app_pid, setup.app_binary = None, ""
            notes.append("The last call app is not open; recording all system audio instead.")
    if setup.screen == "window":
        match = next((w for w in windows if w["id"] == setup.window_id), None)
        match = match or next((w for w in windows if w["title"] == setup.window_title), None)
        match = match or next((w for w in windows if setup.app_pid and w["pid"] == setup.app_pid), None)
        if match:
            setup.window_id, setup.window_title = match["id"], match["title"]
        elif targets["session"] == "x11":
            setup.screen = "off"
            notes.append("The last recorded window is gone; screen recording is off.")
    monitors = [m["name"] for m in targets["monitors"]]
    if setup.screen == "monitor" and monitors and setup.monitor not in monitors:
        setup.monitor = monitors[0]
    if setup.mic and setup.mic not in {m["name"] for m in targets["mics"]}:
        setup.mic = room_mic(targets["mics"]) if setup.room or setup.hybrid else ""
        notes.append(f"The last microphone is unavailable. Using {mic_name(setup.mic, targets['mics'])}.")
    return setup, notes


CALL_HINTS = re.compile(
    r"\b(teams|meet|discord|zoom|webex|slack|jitsi|whereby|skype|signal|whatsapp|telegram|huddle)\b",
    re.IGNORECASE,
)


def call_candidates(windows: list[dict], playing: list[dict]) -> tuple[list[dict], list[dict]]:
    """(suggested, other) call sources, at most one row per process unless several of its windows
    look like calls: a process's windows all share its audio. Suggested are call-looking windows,
    processes playing audio, and audio apps without a window."""
    by_pid: dict[int, list[dict]] = {}
    for w in windows:
        entry = {
            "pid": w["pid"],
            "binary": w["binary"],
            "title": w["title"],
            "audio": w["audio"],
            "window": w["id"],
        }
        by_pid.setdefault(w["pid"], []).append(entry)
    suggested, others = [], []
    for entries in by_pid.values():
        calls = [e for e in entries if CALL_HINTS.search(e["title"])]
        if calls:
            suggested += calls
        elif entries[0]["audio"]:
            suggested.append(entries[0])
        else:
            others.append(entries[0])
    suggested.sort(key=lambda e: (not e["audio"], not CALL_HINTS.search(e["title"])))
    suggested += [
        {
            "pid": a["pid"],
            "binary": a["binary"],
            "title": a["app"] or a["binary"],
            "audio": True,
            "window": None,
        }
        for a in playing
        if a["pid"] and a["pid"] not in by_pid
    ]
    return suggested, others


def entry_title(entry: dict) -> str:
    return f"♪ {entry['title']}" if entry["audio"] else entry["title"]


def db_fraction(db: float) -> float:
    return min(1.0, max(0.0, (db - METER_FLOOR_DB) / -METER_FLOOR_DB))


_SOURCE = re.compile(r"^(.+?):(\d+)")


def age_text(seconds: float) -> str:
    """How long ago a hint appeared, for a glance: `now`, `12 s ago`, `3 min ago`."""
    if seconds < 5:
        return "now"
    return f"{int(seconds)} s ago" if seconds < 60 else f"{int(seconds // 60)} min ago"


def source_label(source: str, date: str) -> str:
    """`knowledge/features/a.md:12 (Scope)` and its date as `a.md:12 · 2026-11-16`."""
    match = _SOURCE.match(source)
    name = f"{Path(match[1]).name}:{match[2]}" if match else source
    return f"{name} · {date}" if date and date != "unknown" else name


def source_path(source: str, workdir: str) -> Path | None:
    """The file a hint cites, when it exists under the folder the hints were researched in."""
    match = _SOURCE.match(source)
    path = Path(workdir) / (match[1] if match else source)
    return path if workdir and path.is_file() else None
