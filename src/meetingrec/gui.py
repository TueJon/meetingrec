"""meetingrec window: quick start with the last setup, or a guided setup, then live recording.

Runs under the system Python (PyGObject, GTK 4, libadwaita) and drives the CLI given in
`MEETINGREC_CMD`: `targets --json` to list what can be recorded, `record|full --events` to
record with JSON-lines levels and warnings. Imports nothing from the meetingrec package.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))  # run as a script under `python -I`
from gui_model import (  # noqa: E402
    CALL_SIGNAL_WAIT,
    METER_FLOOR_DB,
    MIC_SIGNAL_WAIT,
    AudioSignal,
    MeetingView,
    age_text,
    agent_prompt,
    call_candidates,
    db_fraction,
    entry_title,
    fetch_targets,
    knowledge_bases,
    load_setup,
    mic_name,
    refresh_for_today,
    room_mic,
    save_setup,
    selected_mic,
    source_label,
    source_path,
)

APP_ID = "io.github.tuejon.meetingrec"
_PREVIEW_LEVEL = re.compile(r"rms=\(GValueArray\)< ([^,>]+).*?peak=\(GValueArray\)< ([^,>]+)")
_STAGE = re.compile(r"^\[(\w+)\]")
_APP_LOOK = {
    "waiting": ("content-loading-symbolic", "dim-label"),
    "ok": ("object-select-symbolic", "success"),
    "problem": ("dialog-warning-symbolic", "warning"),
}
_SCREEN_STATUS = {
    "waiting": "Recording audio · choose the screen to share",
    "recording": "Recording audio and screen",
    "off": "Recording audio only",
}
HINT_NEW_SECONDS = 20
CSS = """
.hint-chip { border-radius: 6px; padding: 2px 8px; font-size: 0.75em; font-weight: 700; }
.hint-answer { background: @success_bg_color; color: @success_fg_color; }
.hint-ask { background: @accent_bg_color; color: @accent_fg_color; }
.hint-contradiction { background: @error_bg_color; color: @error_fg_color; }
.hint-remind { background: @warning_bg_color; color: @warning_fg_color; }
.hint-mention { background: alpha(currentColor, 0.15); }
.hint-new { background: alpha(@accent_bg_color, 0.14); }
.hint-source { padding: 0 6px; min-height: 0; font-size: 0.8em; font-weight: 400; }
.hint-vote { padding: 0 6px; min-height: 0; }
"""
# ---- small widget helpers ----------------------------------------------------


def page(title: str, child: Gtk.Widget, tag: str) -> Adw.NavigationPage:
    view = Adw.ToolbarView()
    view.add_top_bar(Adw.HeaderBar())
    content = Adw.PreferencesPage()
    holder = Adw.PreferencesGroup()
    holder.add(child)
    content.add(holder)
    view.set_content(content)
    return Adw.NavigationPage(title=title, child=view, tag=tag)


def column(*children: Gtk.Widget) -> Gtk.Box:
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
    for side in ("top", "bottom", "start", "end"):
        getattr(box, f"set_margin_{side}")(18)
    for c in children:
        box.append(c)
    return box


def pill(label: str, style: str | None, on_click) -> Gtk.Button:
    button = Gtk.Button(label=label, halign=Gtk.Align.CENTER)
    button.add_css_class("pill")
    if style:
        button.add_css_class(style)
    # Run after the click gesture ends: pushing a page mid-gesture leaves GTK's pointer state
    # stuck on the old page, and the new page ignores every click.
    button.connect("clicked", lambda *_: GLib.idle_add(lambda: on_click() and False))
    return button


def radio_row(
    title: str, subtitle: str, group: Gtk.CheckButton | None
) -> tuple[Adw.ActionRow, Gtk.CheckButton]:
    check = Gtk.CheckButton(group=group, valign=Gtk.Align.CENTER)
    row = Adw.ActionRow(title=GLib.markup_escape_text(title), subtitle=GLib.markup_escape_text(subtitle))
    row.add_prefix(check)
    row.set_activatable_widget(check)
    return row, check


def nav_buttons(back, next_label: str, on_next) -> Gtk.Box:
    box = Gtk.Box(spacing=12, halign=Gtk.Align.CENTER)
    if back:
        box.append(pill("Back", None, back))
    box.append(pill(next_label, "suggested-action", on_next))
    return box


# ---- level meter --------------------------------------------------------------


class Meter(Gtk.Box):
    def __init__(self, label: str) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.label = Gtk.Label(label=label, xalign=0)
        self.label.add_css_class("caption-heading")
        self.bar = Gtk.LevelBar(min_value=0, max_value=1)
        self.bar.add_offset_value("low", 0.55)
        self.bar.add_offset_value("high", 0.85)
        self.bar.add_offset_value("full", 1.0)
        self.append(self.label)
        self.append(self.bar)

    def set_db(self, db: float) -> None:
        self.bar.set_value(db_fraction(db))


class MicPreview:
    """A throwaway gst pipeline that meters one source while the user picks a microphone."""

    def __init__(self, on_level) -> None:
        self.on_level = on_level
        self.proc: subprocess.Popen | None = None

    def start(self, source: str) -> None:
        self.stop()
        argv = ["gst-launch-1.0", "-m", "pulsesrc"]
        if source:
            argv.append(f"device={source}")
        argv += ["!", "level", "interval=100000000", "!", "fakesink", "sync=false"]
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            match = _PREVIEW_LEVEL.search(line)
            if match:
                GLib.idle_add(self._level, proc, float(match[1]), float(match[2]))

    def _level(self, proc: subprocess.Popen, rms: float, peak: float) -> None:
        if self.proc is proc:
            self.on_level(rms, peak)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self.proc = None


# ---- the window ---------------------------------------------------------------


class Window(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application) -> None:
        super().__init__(application=app, title="Meeting recorder", default_width=560, default_height=720)
        self.setup = load_setup()
        self.targets: dict = {}
        self.proc: subprocess.Popen | None = None
        self.state = "idle"  # idle | recording | stopping | processing
        self.seconds = 0
        self.saved_dir: str | None = None
        self.toasts = Adw.ToastOverlay()
        self.nav = Adw.NavigationView()
        self.toasts.set_child(self.nav)
        self.set_content(self.toasts)
        self.preview: MicPreview | None = None
        self.connect("close-request", self._on_close)
        styles = Gtk.CssProvider()
        styles.load_from_string(CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), styles, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        self.nav.add(self._home_page())
        self.nav.connect(
            "popped", lambda *_: self.nav.get_visible_page().get_tag() == "home" and self._refresh_home_live()
        )

    # ---- data

    def _load_targets(self) -> bool:
        try:
            self.targets = fetch_targets()
            return True
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self.toast(f"Could not list audio sources: {exc}")
            return False

    def toast(self, text: str) -> None:
        self.toasts.add_toast(Adw.Toast(title=GLib.markup_escape_text(text), timeout=6))

    def _windows(self) -> list[dict]:
        return [w for w in self.targets.get("windows", []) if w["pid"] != os.getpid() and w["title"]]

    # ---- home

    def _home_page(self) -> Adw.NavigationPage:
        icon = Gtk.Image(icon_name="audio-input-microphone-symbolic", pixel_size=96, margin_top=12)
        icon.add_css_class("dim-label")
        heading = Gtk.Label(label="Meeting recorder")
        heading.add_css_class("title-1")
        intro = Gtk.Label(
            label="Records your microphone, the call and optionally a window, "
            "then writes a transcript (locally or with Gemini in the cloud) and minutes.",
            wrap=True,
            max_width_chars=60,
            justify=Gtk.Justification.CENTER,
        )
        group = Adw.PreferencesGroup()
        self.title_row = Adw.EntryRow(title="Title")
        self.title_row.set_text(self.setup.title if self.setup.title != "meeting" else "")
        group.add(self.title_row)
        self.quick_label = Gtk.Label(
            label=self.setup.describe(), wrap=True, max_width_chars=60, justify=Gtk.Justification.CENTER
        )
        self.quick_label.add_css_class("dim-label")
        self.home_live = Adw.PreferencesGroup()
        folder = Gtk.Button(label="Open recordings folder", halign=Gtk.Align.CENTER)
        folder.add_css_class("flat")
        folder.connect("clicked", lambda *_: self._load_targets() and self._open(self.targets["out_root"]))
        body = column(
            icon,
            heading,
            intro,
            group,
            self.home_live,
            pill("Quick start", "suggested-action", self._quick_start),
            self.quick_label,
            pill("Set up recording…", None, self._wizard),
            folder,
        )
        self.home_live_rows: list[Adw.PreferencesRow] = []
        self._refresh_home_live()
        return page("Meeting recorder", body, "home")

    def _refresh_home_live(self) -> None:
        for row in self.home_live_rows:
            self.home_live.remove(row)
        self.home_live_rows = self._live_rows()
        for row in self.home_live_rows:
            self.home_live.add(row)

    def _live_rows(self) -> list[Adw.PreferencesRow]:
        """The live hints switch and its knowledge base, written straight into the setup."""
        live = Adw.SwitchRow(
            title="Live hints",
            subtitle="Transcribes as you talk; a quick Claude model looks things up and suggests what to "
            "ask or mention. Keep this window off a shared screen.",
        )
        live.set_active(self.setup.live)
        rows: list[Adw.PreferencesRow] = [live]
        folders = knowledge_bases()

        def sync(*_) -> None:
            self.setup.live = live.get_active()
            if len(rows) > 1:
                self.setup.hints_in = folders[rows[1].get_selected()]
            self.quick_label.set_text(self.setup.describe())

        if folders:
            research = Adw.ComboRow(
                title="Research in", model=Gtk.StringList.new([Path(f).name for f in folders])
            )
            if self.setup.hints_in in folders:
                research.set_selected(folders.index(self.setup.hints_in))
            live.bind_property("active", research, "sensitive", GObject.BindingFlags.SYNC_CREATE)
            research.connect("notify::selected", sync)
            rows.append(research)
        live.connect("notify::active", sync)
        return rows

    def _title(self) -> str:
        return self.title_row.get_text().strip() or "meeting"

    def _quick_start(self) -> None:
        if not self._load_targets():
            return
        self.setup.title = self._title()
        self.setup, notes = refresh_for_today(self.setup, self.targets)
        for note in notes:
            self.toast(note)
        self._start()

    # ---- wizard

    def _wizard(self) -> None:
        if not self._load_targets():
            return
        self.setup.title = self._title()
        self.nav.push(self._kind_page())

    def _kind_page(self) -> Adw.NavigationPage:
        group = Adw.PreferencesGroup(title="What kind of meeting?")
        call, call_check = radio_row(
            "Online call", "Teams, Meet, Discord … your mic plus the call's audio", None
        )
        room, room_check = radio_row(
            "In the room",
            "Everyone around one microphone. Nothing the laptop plays is recorded.",
            call_check,
        )
        hybrid, hybrid_check = radio_row(
            "Hybrid meeting",
            "People in the room and on the call. Records both on separate tracks.",
            call_check,
        )
        selected = room_check if self.setup.room else hybrid_check if self.setup.hybrid else call_check
        selected.set_active(True)
        group.add(call)
        group.add(room)
        group.add(hybrid)

        def next_step() -> None:
            room, hybrid = room_check.get_active(), hybrid_check.get_active()
            if (room, hybrid) != (self.setup.room, self.setup.hybrid):
                self.setup.mic = ""
            self.setup.room, self.setup.hybrid = room, hybrid
            self.nav.push(self._mic_page() if self.setup.room else self._call_page())

        return page("Meeting type", column(group, nav_buttons(None, "Next", next_step)), "kind")

    def _call_page(self) -> Adw.NavigationPage:
        group = Adw.PreferencesGroup(
            title="Where is the call?",
            description="Only this app's audio is recorded, so music or videos elsewhere stay out. "
            "♪ marks apps playing audio right now.",
        )
        refresh = Gtk.Button(
            icon_name="view-refresh-symbolic", valign=Gtk.Align.CENTER, tooltip_text="Refresh"
        )
        refresh.add_css_class("flat")
        group.set_header_suffix(refresh)
        system, system_check = radio_row(
            "All system audio", "Everything the laptop plays, including music", None
        )
        group.add(system)
        rows: list[tuple[Gtk.CheckButton, dict | None]] = [(system_check, None)]
        suggested, others = call_candidates(self._windows(), self.targets.get("apps", []))
        for entry in suggested:
            row, check = radio_row(entry_title(entry), entry["binary"], system_check)
            group.add(row)
            rows.append((check, entry))
        if others:
            more = Adw.ExpanderRow(title="Other apps", subtitle=f"{len(others)} more")
            for entry in others:
                row, check = radio_row(entry_title(entry), entry["binary"], system_check)
                more.add_row(row)
                rows.append((check, entry))
            group.add(more)
        previous = next(
            (
                c
                for c, e in rows
                if e and e["pid"] == self.setup.app_pid and e["title"] == self.setup.app_title
            ),
            None,
        )
        (previous or (rows[1][0] if suggested else system_check)).set_active(True)

        def refresh_page(*_) -> None:
            if self._load_targets():
                self.nav.pop()
                self.nav.push(self._call_page())

        refresh.connect("clicked", refresh_page)

        def next_step() -> None:
            entry = next(e for c, e in rows if c.get_active())
            if entry:
                self.setup.app_pid, self.setup.app_binary = entry["pid"], entry["binary"]
                self.setup.app_title = entry["title"]
                if entry["window"]:
                    self.setup.window_id, self.setup.window_title = entry["window"], entry["title"]
            else:
                self.setup.app_pid, self.setup.app_binary, self.setup.app_title = None, "", ""
            self.nav.push(self._mic_page())

        return page("Call audio", column(group, nav_buttons(self.nav.pop, "Next", next_step)), "call")

    def _mic_page(self) -> Adw.NavigationPage:
        group = Adw.PreferencesGroup(title="Microphone")
        meter = Meter("Input level")
        status = Gtk.Label(xalign=0, wrap=True, css_classes=["dim-label"])
        test = AudioSignal(time.monotonic())

        def on_level(rms: float, peak: float) -> None:
            meter.set_db(rms)
            test.update(peak, time.monotonic())

        preview = self.preview = MicPreview(on_level)
        mics = self.targets["mics"]
        names = [""] + [m["name"] for m in mics]
        labels = [f"System default · {mic_name('', mics)}"] if selected_mic("", mics) else ["System default"]
        labels += [m["description"] for m in mics]
        combo = Adw.ComboRow(title="Input", model=Gtk.StringList.new(labels))
        initial = self.setup.mic
        if initial not in names or not initial:
            initial = room_mic(mics) if self.setup.room or self.setup.hybrid else ""
        combo.set_selected(names.index(initial))
        group.add(combo)
        muted = Adw.Banner(title="This microphone is muted", button_label="Unmute")
        group_box = column(muted, group, meter, status)
        timer = None

        def current() -> str:
            return names[combo.get_selected()]

        def source_name() -> str:
            mic = selected_mic(current(), mics)
            return mic["name"] if mic else "@DEFAULT_SOURCE@"

        def update_status() -> bool:
            state = subprocess.run(
                ["pactl", "get-source-mute", source_name()], capture_output=True, text=True
            )
            is_muted = state.stdout.strip().endswith("yes")
            muted.set_revealed(is_muted)
            signal_status = test.status(time.monotonic())
            label = {
                "waiting": "Speak to test this microphone.",
                "active": "Microphone signal detected.",
                "silent": "No signal detected. Speak near the microphone or choose another input.",
                "stalled": "No audio data. Check the connection or choose another input.",
            }[signal_status]
            status.set_text("Unmute the microphone to test it." if is_muted else label)
            return True

        def update(*_) -> None:
            nonlocal test
            meter.set_db(METER_FLOOR_DB)
            test = AudioSignal(time.monotonic())
            preview.start(source_name())
            update_status()

        def unmute(*_) -> None:
            subprocess.run(["pactl", "set-source-mute", source_name(), "0"], capture_output=True)
            update()

        def showing(*_) -> None:
            nonlocal timer
            update()
            timer = GLib.timeout_add_seconds(1, update_status)

        def hidden(*_) -> None:
            nonlocal timer
            if timer is not None:
                GLib.source_remove(timer)
                timer = None
            preview.stop()

        combo.connect("notify::selected", update)
        muted.connect("button-clicked", unmute)

        def next_step() -> None:
            self.setup.mic = current()
            self.nav.push(self._screen_page())

        nav_page = page("Microphone", column(group_box, nav_buttons(self.nav.pop, "Next", next_step)), "mic")
        nav_page.connect("hidden", hidden)
        nav_page.connect("showing", showing)
        return nav_page

    def _screen_page(self) -> Adw.NavigationPage:
        x11 = self.targets.get("session") == "x11"
        group = Adw.PreferencesGroup(
            title="Record the screen too?",
            description="Slides and shared screens become keyframes in the minutes. 2 frames per second.",
        )
        off, off_check = radio_row("No screen recording", "Audio only", None)
        window, window_check = radio_row(
            "A window",
            "Only that window, even when covered" if x11 else "Chosen in the system dialog",
            off_check,
        )
        monitor, monitor_check = radio_row(
            "A whole monitor", "Includes notifications and everything else on it", off_check
        )
        for row in (off, window, monitor):
            group.add(row)
        windows = self._windows()
        window_combo = monitor_combo = None
        if x11 and windows:
            window_combo = Adw.ComboRow(
                title="Window", model=Gtk.StringList.new([w["title"] for w in windows])
            )
            ids = [w["id"] for w in windows]
            if self.setup.window_id in ids:
                window_combo.set_selected(ids.index(self.setup.window_id))
            group.add(window_combo)
        monitors = self.targets.get("monitors", [])
        if x11 and monitors:
            labels = [f"{m['name']} ({m['width']}×{m['height']})" for m in monitors]
            monitor_combo = Adw.ComboRow(title="Monitor", model=Gtk.StringList.new(labels))
            names = [m["name"] for m in monitors]
            if self.setup.monitor in names:
                monitor_combo.set_selected(names.index(self.setup.monitor))
            group.add(monitor_combo)
        {"window": window_check, "monitor": monitor_check}.get(self.setup.screen, off_check).set_active(True)

        def sync(*_) -> None:
            if window_combo:
                window_combo.set_sensitive(window_check.get_active())
            if monitor_combo:
                monitor_combo.set_sensitive(monitor_check.get_active())

        for check in (off_check, window_check, monitor_check):
            check.connect("toggled", sync)
        sync()

        def next_step() -> None:
            self.setup.screen = "window" if window_check.get_active() else "off"
            if monitor_check.get_active():
                self.setup.screen = "monitor"
            if window_combo and self.setup.screen == "window":
                chosen = windows[window_combo.get_selected()]
                self.setup.window_id, self.setup.window_title = chosen["id"], chosen["title"]
            if monitor_combo and self.setup.screen == "monitor":
                self.setup.monitor = monitors[monitor_combo.get_selected()]["name"]
            self.nav.push(self._ready_page())

        return page("Screen", column(group, nav_buttons(self.nav.pop, "Next", next_step)), "screen")

    def _ready_page(self) -> Adw.NavigationPage:
        group = Adw.PreferencesGroup()
        title = Adw.EntryRow(title="Title")
        title.set_text(self.setup.title if self.setup.title != "meeting" else "")
        group.add(title)
        group.add(Adw.ActionRow(title="Setup", subtitle=GLib.markup_escape_text(self.setup.describe())))
        mics = self.targets["mics"]
        microphone = selected_mic(self.setup.mic, mics)
        mic_label = mic_name(self.setup.mic, mics)
        if microphone and microphone.get("muted"):
            mic_label += " · Muted"
        group.add(Adw.ActionRow(title="Microphone", subtitle=GLib.markup_escape_text(mic_label)))
        if self.targets.get("output_muted"):
            subtitle = "Your microphone can still record the room."
            if not self.setup.room:
                subtitle = "Your microphone still works. Check the call audio meter after starting."
            group.add(Adw.ActionRow(title="Audio output is muted", subtitle=subtitle))
        after = Adw.PreferencesGroup(title="Afterwards")
        process = Adw.SwitchRow(title="Transcribe and summarize", subtitle="Runs when you stop")
        process.set_active(self.setup.process)
        engines = ["local", "gemini"]
        engine = Adw.ComboRow(
            title="Transcription",
            model=Gtk.StringList.new(["Local (Whisper)", "Cloud (Gemini)"]),
        )
        engine.set_selected(engines.index(self.setup.asr) if self.setup.asr in engines else 0)
        fast = Adw.SwitchRow(title="Faster, less accurate model")
        fast.set_active(self.setup.fast)

        def sync(*_) -> None:
            engine.set_sensitive(process.get_active())
            fast.set_sensitive(process.get_active() and engine.get_selected() == 0)

        process.connect("notify::active", sync)
        engine.connect("notify::selected", sync)
        sync()
        after.add(process)
        after.add(engine)
        after.add(fast)
        during = Adw.PreferencesGroup(title="During the meeting")
        for row in self._live_rows():
            during.add(row)

        def start() -> None:
            self.setup.title = title.get_text().strip() or "meeting"
            self.title_row.set_text(title.get_text().strip())
            self.setup.process, self.setup.fast = process.get_active(), fast.get_active()
            self.setup.asr = engines[engine.get_selected()]
            if self._load_targets():
                self.setup, notes = refresh_for_today(self.setup, self.targets)
                for note in notes:
                    self.toast(note)
                self._start()

        ready = page("Ready", column(group, after, during), "ready")
        actions = Gtk.ActionBar()
        actions.set_center_widget(pill("Start recording", "suggested-action", start))
        ready.get_child().add_bottom_bar(actions)
        return ready

    # ---- recording

    def _start(self) -> None:
        save_setup(self.setup)
        self.quick_label.set_text(self.setup.describe())
        self.seconds = 0
        self.saved_dir = None
        mic = selected_mic(self.setup.mic, self.targets["mics"])
        capture_setup = replace(self.setup, mic=mic["name"]) if mic else self.setup
        self.proc = subprocess.Popen(
            capture_setup.argv(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.state = "starting"
        self.nav.push(self._recording_page())
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        GLib.timeout_add_seconds(1, self._tick)

    def _recording_page(self) -> Adw.NavigationPage:
        self.clock = Gtk.Label(label="0:00", valign=Gtk.Align.CENTER)
        self.clock.add_css_class("title-1")
        self.clock.add_css_class("numeric")
        self.status = Gtk.Label(label="Starting …", xalign=0, ellipsize=3)
        self.status.add_css_class("dim-label")
        self.banner = Adw.Banner()
        self.warnings: dict[str, str] = {}
        self.meters = {}
        self.track_signals = {}
        self.track_statuses = {}
        self.track_names = {}
        self.capture_started = time.monotonic()
        meter_box = Gtk.Box(spacing=12, homogeneous=True)
        room_mic_track = self.setup.room or self.setup.hybrid
        tracks = [("room", "Room microphone")] if room_mic_track else [("mic", "Microphone")]
        if not self.setup.room:
            tracks.append(("system", "Call audio"))
        mic = mic_name(self.setup.mic, self.targets["mics"])
        call_source = self.setup.app_title if self.setup.app_pid else "All system audio"
        for role, label in tracks:
            meter = self.meters[role] = Meter(label)
            source = call_source if role == "system" else mic
            source_label = Gtk.Label(label=source, xalign=0, ellipsize=3, tooltip_text=source)
            source_label.add_css_class("caption")
            meter.append(source_label)
            status = Gtk.Label(label="Waiting for audio…", xalign=0, wrap=True, css_classes=["dim-label"])
            meter.append(status)
            self.track_signals[role] = AudioSignal(
                self.capture_started, CALL_SIGNAL_WAIT if role == "system" else MIC_SIGNAL_WAIT
            )
            self.track_names[role] = label
            self.track_statuses[role] = status
            meter_box.append(meter)
        self.meeting_app = MeetingView(self.capture_started)
        self.app_icon = Gtk.Image()
        self.app_text = Gtk.Label(xalign=0, wrap=True, lines=2, ellipsize=3)
        self.app_row = Gtk.Box(spacing=8, visible=not self.setup.room)
        self.app_row.append(self.app_icon)
        self.app_row.append(self.app_text)
        self._update_meeting_app(self.capture_started)
        self.stop_button = pill("Stop", "destructive-action", self._stop)
        self.stop_button.set_valign(Gtk.Align.CENTER)
        self.spinner = Gtk.Spinner(visible=False)
        self.log = Gtk.TextView(editable=False, monospace=True, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        log_scroller = Gtk.ScrolledWindow(min_content_height=160, child=self.log)
        self.log_expander = Gtk.Expander(label="Details", child=log_scroller)
        self.done_box = Gtk.Box(spacing=12, halign=Gtk.Align.CENTER, visible=False)
        self.copy_button = pill("Copy for agent", None, self._copy_for_agent)
        self.copy_button.set_visible(False)
        self.new_button = pill("New recording", "flat", self._home)
        self.new_button.set_visible(False)
        self.heard = Gtk.Label(
            label="Listening …", xalign=0, wrap=True, lines=2, ellipsize=3, visible=self.setup.live
        )
        self.heard.add_css_class("dim-label")
        self.hints = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE, css_classes=["boxed-list"])
        self.hints.set_placeholder(Gtk.Label(label="No hints yet", margin_top=12, margin_bottom=12))
        self.hint_rows: dict[int, Gtk.ListBoxRow] = {}
        self.hint_ages: list[tuple[float, int, Gtk.Label]] = []
        self.live_dir = self.live_workdir = ""
        hints_scroller = Gtk.ScrolledWindow(child=self.hints, visible=self.setup.live, vexpand=True)
        title = Gtk.Label(label=self.setup.title, xalign=0, ellipsize=3, css_classes=["heading"])
        title.set_tooltip_text(f"{self.setup.describe()}\nMicrophone: {mic}")
        names = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.CENTER, hexpand=True)
        names.append(title)
        names.append(self.status)
        top = Gtk.Box(spacing=16)
        for widget in (self.clock, names, self.stop_button, self.spinner):
            top.append(widget)
        body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(body, f"set_margin_{side}")(12)
        body.append(top)
        if self.targets.get("output_muted"):
            muted_output = Gtk.Label(
                label="Audio output was muted at start", xalign=0, css_classes=["dim-label", "caption"]
            )
            body.append(muted_output)
        for widget in (
            meter_box,
            self.app_row,
            hints_scroller,
            self.heard,
            self.done_box,
            self.copy_button,
            self.new_button,
            self.log_expander,
        ):
            body.append(widget)
        view = Adw.ToolbarView()
        view.add_top_bar(Adw.HeaderBar())
        view.add_top_bar(self.banner)
        view.set_content(body)
        nav_page = Adw.NavigationPage(title="Recording", child=view, tag="recording")
        nav_page.set_can_pop(False)
        return nav_page

    def _hint_row(self, event: dict) -> Gtk.ListBoxRow:
        chip = Gtk.Label(label=event["kind"].upper(), valign=Gtk.Align.START)
        chip.add_css_class("hint-chip")
        chip.add_css_class(f"hint-{event['kind']}")
        chip.set_size_request(118, -1)
        headline = Gtk.Label(label=event["headline"] or event["text"], xalign=0, wrap=True)
        headline.add_css_class("heading")
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        text.append(headline)
        if event["headline"] and event["text"]:
            text.append(Gtk.Label(label=event["text"], xalign=0, wrap=True))
        minutes, seconds = divmod(int(event["at"]), 60)
        age = Gtk.Label(label="now", css_classes=["dim-label", "caption"])
        age.set_tooltip_text(f"said at {minutes}:{seconds:02d}")
        self.hint_ages.append((time.monotonic(), int(event["at"]), age))
        source = Gtk.Button(
            label=source_label(event["file"], event["date"]), css_classes=["flat", "hint-source"]
        )
        source.set_tooltip_text(event["source"])
        path = source_path(event["file"], self.live_workdir)
        source.set_sensitive(path is not None)
        source.connect("clicked", lambda *_: self._open(path))
        foot = Gtk.Box(spacing=6)
        foot.append(age)
        for shown, note in ((event["replaces"], "· updated"), (event["pending"], "· checking …")):
            if shown:
                foot.append(Gtk.Label(label=note, css_classes=["dim-label", "caption"]))
        foot.append(source)
        foot.append(Gtk.Box(hexpand=True))
        votes = {
            vote: Gtk.ToggleButton(label=label, css_classes=["flat", "hint-vote"])
            for vote, label in (("up", "👍"), ("down", "👎"))
        }
        votes["down"].set_group(votes["up"])
        for button in votes.values():
            button.connect("toggled", lambda *_: self._vote(event["id"], votes))
            button.set_visible(not event["pending"])
            foot.append(button)
        text.append(foot)
        box = Gtk.Box(spacing=12, margin_top=8, margin_bottom=8, margin_start=12, margin_end=12)
        box.append(chip)
        box.append(text)
        row = Gtk.ListBoxRow(child=box, activatable=False)
        row.add_css_class("hint-new")
        GLib.timeout_add_seconds(HINT_NEW_SECONDS, lambda: row.remove_css_class("hint-new") and False)
        return row

    def _vote(self, hint: int, votes: dict) -> None:
        chosen = next((vote for vote, button in votes.items() if button.get_active()), "")
        with (Path(self.live_dir) / "feedback.jsonl").open("a") as feedback:
            feedback.write(json.dumps({"hint": hint, "vote": chosen}) + "\n")

    def _tick(self) -> bool:
        if self.state == "starting":
            return True
        if self.state != "recording":
            return False
        now = time.monotonic()
        self.seconds = int(now - self.capture_started)
        self._update_track_statuses(now)
        self._update_meeting_app(now)
        for shown, _at, label in self.hint_ages:
            label.set_text(age_text(now - shown))
        h, rest = divmod(self.seconds, 3600)
        self.clock.set_text(f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}")
        return True

    def _update_meeting_app(self, now: float) -> None:
        state, text = self.meeting_app.status(now)
        icon, style = _APP_LOOK[state]
        self.app_icon.set_from_icon_name(icon)
        self.app_icon.set_css_classes([style])
        self.app_text.set_text(text)
        self.app_text.set_tooltip_text(text)

    def _show_warnings(self) -> None:
        self.banner.set_title(GLib.markup_escape_text("\n".join(self.warnings.values())))
        self.banner.set_revealed(bool(self.warnings))

    def _update_track_statuses(self, now: float) -> None:
        for role, signal_state in self.track_signals.items():
            status = signal_state.status(now)
            if role != "system" and "mic-muted" in self.warnings:
                label = "Muted · unmute the microphone in Sound settings."
            elif status == "silent" and signal_state.last_signal is not None:
                label = "Quiet · signal detected earlier"
            else:
                label = {
                    "waiting": "Waiting for audio…",
                    "active": "Signal detected",
                    "silent": "No recent audio · check the call source."
                    if role == "system"
                    else "No recent audio · check the microphone.",
                    "stalled": "No audio data · check the connection.",
                }[status]
            if status == "stalled":
                self.meters[role].set_db(METER_FLOOR_DB)
            self.track_statuses[role].set_text(label)

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            GLib.idle_add(self._on_line, line.rstrip("\n"))
        GLib.idle_add(self._on_exit, proc.wait())

    def _on_line(self, line: str) -> bool:
        if line.startswith("{"):
            try:
                self._on_event(json.loads(line))
                return False
            except ValueError:
                pass
        buffer = self.log.get_buffer()
        buffer.insert(buffer.get_end_iter(), line + "\n")
        if self.state == "processing" and _STAGE.match(line):
            self.status.set_text(line)
        return False

    def _on_event(self, event: dict) -> None:
        kind = event["event"]
        if kind == "level" and event["role"] in self.meters:
            role = event["role"]
            now = time.monotonic()
            self.meters[role].set_db(event["rms"])
            self.track_signals[role].update(event["peak"], now)
            if role != "system" and self.track_signals[role].last_signal == now:
                for warning in ("mic-muted", "mic-dropout"):
                    if self.warnings.pop(warning, None):
                        self._show_warnings()
            if self.state == "recording":
                self._update_track_statuses(now)
        elif kind == "recording" and self.state == "starting":
            self.state = "recording"
            self.capture_started = time.monotonic()
            for signal_state in self.track_signals.values():
                signal_state.started = self.capture_started
            self.status.set_text("Recording")
            self._update_track_statuses(self.capture_started)
        elif kind == "screen" and self.state == "recording":
            self.status.set_text(_SCREEN_STATUS[event["state"]])
        elif kind == "meeting-app" and self.state == "recording":
            self.meeting_app.update(event, time.monotonic())
            self._update_meeting_app(time.monotonic())
        elif kind == "warning":
            if event["kind"] == "mic-dropout" and "mic-muted" in self.warnings:
                return
            self.warnings[event["kind"]] = event["message"]
            self._show_warnings()
        elif kind == "transcript":
            self.heard.set_text(f"{event['speaker']}: {event['text']}")
        elif kind == "live":
            self.live_dir, self.live_workdir = event["dir"], event["workdir"]
        elif kind == "hint":
            replaced = self.hint_rows.pop(event["replaces"], None)
            if replaced:
                self.hints.remove(replaced)
            self.hint_rows[event["id"]] = self._hint_row(event)
            self.hints.prepend(self.hint_rows[event["id"]])
        elif kind == "hint-checked":
            self.hints.remove(self.hint_rows.pop(event["id"]))
        elif kind == "saved":
            self.saved_dir = event["dir"]
        elif kind == "processing":
            self.state = "processing"
            self.status.set_text("Transcribing …")
            for _shown, at, label in self.hint_ages:
                label.set_text(f"{at // 60}:{at % 60:02d}")
            self.stop_button.set_visible(False)
            for meter in self.meters.values():
                meter.set_visible(False)
            self.app_row.set_visible(False)
            self.spinner.set_visible(True)
            self.spinner.start()

    def _stop(self) -> None:
        if self.proc and self.state in ("starting", "recording"):
            self.state = "stopping"
            self.status.set_text("Finishing the file …")
            self.stop_button.set_sensitive(False)
            os.killpg(self.proc.pid, signal.SIGINT)

    def _on_exit(self, code: int) -> bool:
        closing = self.state == "closing"
        self.state = "idle"
        if closing:
            self.close()
            return False
        self.spinner.stop()
        self.spinner.set_visible(False)
        self.stop_button.set_visible(False)
        for meter in self.meters.values():
            meter.set_visible(False)
        if code == 0:
            self.status.set_text("Done · recording saved" if self.setup.process else "Recording saved")
            unheard = [
                self.track_names[role]
                for role, state in self.track_signals.items()
                if state.last_signal is None
            ]
            if unheard:
                self.warnings["no-signal"] = f"No signal detected on: {', '.join(unheard)}."
                self._show_warnings()
        else:
            message = "Recording saved · processing failed" if self.saved_dir else "Recording failed"
            self.status.set_text(message)
            self.log_expander.set_expanded(True)
        if self.saved_dir:
            folder = Path(self.saved_dir)
            for name, label, style in (
                ("summary.md", "Minutes", "suggested-action"),
                ("transcript.md", "Transcript", None),
            ):
                if (folder / name).exists():
                    self.done_box.append(pill(label, style, lambda p=folder / name: self._open(p)))
            self.done_box.append(pill("Folder", None, lambda: self._open(folder)))
        self.done_box.set_visible(bool(self.saved_dir))
        self.copy_button.set_visible(bool(self.saved_dir))
        self.new_button.set_visible(True)
        self.nav.find_page("recording").set_can_pop(True)
        return False

    def _home(self) -> None:
        self.nav.pop_to_tag("home")

    def _copy_for_agent(self) -> None:
        self.get_clipboard().set(agent_prompt(self.setup.title, Path(self.saved_dir)))
        self.toast("Prompt copied: paste it into your agent")

    def _open(self, path) -> None:
        Gio.AppInfo.launch_default_for_uri(Path(path).as_uri(), None)

    def _on_close(self, *_) -> bool:
        if self.state == "idle":
            if self.preview:
                self.preview.stop()
            return False
        if self.state in ("closing", "stopping"):
            self.state = "closing"
            return True
        dialog = Adw.AlertDialog(
            heading="Still running",
            body="Stop the recording and finish the file first, then close."
            if self.state in ("starting", "recording")
            else "The transcript is still being written. Closing cancels it; the recording itself is saved.",
        )
        dialog.add_response("cancel", "Keep running")
        dialog.add_response(
            "close", "Stop and close" if self.state in ("starting", "recording") else "Close anyway"
        )
        dialog.set_response_appearance("close", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.connect("response", self._on_close_response)
        dialog.present(self)
        return True

    def _on_close_response(self, _dialog, response: str) -> None:
        if response != "close" or not self.proc:
            return
        if self.state in ("starting", "recording"):
            self._stop()
        else:
            os.killpg(self.proc.pid, signal.SIGTERM)
        self.state = "closing"


def main() -> int:
    app = Adw.Application(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)

    def activate(application: Adw.Application) -> None:
        window = application.get_active_window() or Window(application)
        window.present()

    app.connect("activate", activate)
    return app.run(sys.argv[:1])


if __name__ == "__main__":
    sys.exit(main())
