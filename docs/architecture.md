# Architecture

`src/meetingrec/`:

- `model.py`: the shared data model (`Transcript`, `Segment`, `Word`, `SpeakerInfo`,
  `Keyframe`). All times are seconds on the meeting timeline, where 0 is the moment
  the capture pipeline started.
- `config.py`: `~/.config/meetingrec/config.toml`. Unknown keys are errors.
- `session.py`: the meeting directory and `meeting.json`. Also extracts each track to
  a 16 kHz WAV, with its start offset, and loads 0.1 directories (`audio.wav`) as a
  single `mixed` track.
- `capture/portal.py`: the xdg-desktop-portal ScreenCast handshake (jeepney).
- `capture/x11.py`: window/monitor selection with xdotool/xrandr on X11 sessions, recorded
  with `ximagesrc` (the portal shows no picker on GNOME/X11).
- `capture/apps.py`: per-application audio. A null sink is the capture bus; a watcher
  thread links the chosen process tree's playback streams into it (`pw-link`).
- `capture/targets.py`: mics, playing apps, windows and monitors for `targets --json`.
- `capture/recorder.py`: one `gst-launch-1.0 -e` pipeline writes `recording.mka`; a second
  writes `screen.mkv` once the screen is chosen, with its start offset in `meeting.json`. Audio tracks are tagged by role and the stream indices are mapped
  from those tags after recording. Online calls use `mic` + `system`, room meetings
  use `room`, and hybrid meetings use `room` + `system`. `audiorate` keeps dropouts
  as silence; `level` messages (`gst-launch -m`) feed
  live meters and the dropout check; `--events` prints them as JSON lines.
- `capture/speaking.py`: a listener on 127.0.0.1 while a call is recorded. The Chrome extension
  (`extension/`) posts who is speaking on the Teams page, read from the `::before` opacity of
  `voice-level-stream-outline`; rows go to `speaking.jsonl` on the meeting timeline. Only the
  extension's own origin is accepted.
- `gui.py`: GTK 4 / libadwaita window, run by the system Python (`gui_launcher.py`); it
  imports nothing from the package and drives the CLI (`targets --json`, `--events`).
- `transcribe.py`: faster-whisper per track (no VAD on a `room` track), plus echo
  dropping on microphone tracks when system audio is available.
- `live.py`: live mode. The recorder tees each track into `live/<role>.pcm` (16 kHz
  s16le); `Transcriber` decodes new audio per tick and holds back a segment cut at the
  end of the chunk, `Hinter` runs two Claude CLI calls per look over the recent transcript (read-only
  tools, run in `live.workdir`, without user settings or hooks): one researches drafts,
  one checks each draft against its source, the newest lines and the hints already shown, and may
rewrite it, change its kind or park it for later. Each look is a line in
  `live/hint-log.jsonl`. `review` compares the hints with the final transcript after
  `full`. `replay` feeds a recorded meeting's WAVs instead.
- `cloud_asr.py`: the `gemini` engine: Gemini Transcribe on Vertex AI over REST with a
  `gcloud` access token, chunks cut at the quietest moment before 10 minutes.
- `diarize.py`: pyannote on the `system`, `room`, or legacy `mixed` track, and assignment
  of speakers per word. Hybrid meetings diarize both tracks with distinct labels.
- `speakers.py`: the voiceprint DB (`~/.local/share/meetingrec/voices.json`) and
  naming.
- `meeting_app.py`: names from `speaking.jsonl`. They name unnamed pyannote clusters, or label
  the words directly when there are none.
- `render.py`: the transcript outputs and `transcript_lines()`, which the summary
  consumes.
- `visual.py`: screen keyframes for the summary.
- `summarize.py`: the Claude CLI call (`--json-schema`), deterministic validation,
  and the summary renderers.
- `pipeline.py`: processing order. `cli.py`: Click commands. `doctor.py`:
  environment checks.
