# meetingrec

Local meeting recorder for Linux desktops. It records your microphone, the call's
audio (only the call app's, if you like) and (optionally) the screen in one synchronized
file. It then transcribes each
track with Whisper, tells the remote speakers apart, recognizes voices it has met
before, and asks the Claude CLI for structured minutes. The tool checks those minutes
against the transcript before writing them.

German-first, works for any Whisper language. Everything except the summary runs locally,
unless you pick cloud transcription (Gemini 3.5 Transcribe on Google Cloud).

## What you get per meeting

```text
~/Recordings/meetings/2026-10-08_141500_kickoff/
  meeting.json      start time, tracks, sources
  recording.mka     mic + system audio as two separate FLAC tracks
  screen.mkv        the screen as H.264 when recorded with --screen
  notes.md          optional; your own notes, treated as authoritative by the summary
  transcript.md     speaker-labelled transcript with timestamps
  transcript.{txt,srt,vtt,json}
  summary.md        minutes: summary, key points, decisions, to-dos, open questions
  summary.json      the structured minutes plus validation results
  frames/           screen keyframes the summary looked at
```

## How it works

1. **Capture**: one GStreamer pipeline writes the microphone and the system-audio
   monitor as separate tracks. With `--app`, the second track holds only one
   application's audio (Teams, Meet in a browser, Discord): a private PipeWire sink is
   linked to that app's playback streams, so music or videos elsewhere stay out. With
   `--room` (in-person meetings), only the microphone is recorded. Capture dropouts
   become silence instead of shifting the timeline, and a mic that delivers nothing
   (muted, or stalling under load) is reported while you record. With `--screen`, a second pipeline writes the screen, encoded with
   NVENC or x264: the PipeWire stream from the xdg-desktop-portal ScreenCast API, or
   `ximagesrc` on X11 sessions. Audio starts
   at once and never waits for the screen choice; the screen's start offset is stored, so
   keyframes and transcript timestamps line up.
2. **Transcribe**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) runs
   `large-v3` on each track (`--fast` uses `large-v3-turbo`), with Silero VAD, word
   timestamps, and your glossary as hotwords. The room mic in `--room` and `--hybrid`
   skips VAD to retain far-field speech. In an online call, the mic track is you. If the mic picks
   up words that were played over loudspeakers at the same moment, they are dropped.
   With `--asr gemini` (or `engine = "gemini"`, or "Cloud (Gemini)" in the window),
   [Gemini 3.5 Transcribe](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-transcribe)
   on Vertex AI transcribes instead: the audio leaves the machine, signed in through your
   `gcloud` login, in 10-minute chunks cut at pauses and sent in parallel, with the glossary
   as custom vocabulary. Diarization and naming still run locally.
3. **Diarize**: [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   separates speakers on the system and room tracks when present.
4. **Identify**: each remote speaker's voice embedding is compared with the voiceprints
   you have stored. Known voices get their name. Unknown ones stay `SPEAKER_NN` until
   you name them once.
5. **Summarize**: the Claude CLI returns schema-checked JSON. The prompt includes:
   - the meeting date, weekday and a calendar
   - the list of known participant names
   - your glossary and `notes.md`
   - the screen keyframes

   meetingrec then checks every item mechanically:
   - owners must be known participants
   - due dates must match the weekday that was said
   - timestamps must exist
   - quotes must appear in the transcript near their timestamp

   Anything that fails is marked ⚠️ instead of being trusted.

## Requirements

- Linux with PipeWire (or PulseAudio) and GStreamer 1.22+ with the `good`/`bad`/`ugly`
  plugin sets and `gstreamer1.0-pipewire` (screen capture). On Debian/Ubuntu:
  `sudo apt install gstreamer1.0-pipewire gstreamer1.0-plugins-{good,bad,ugly} ffmpeg pulseaudio-utils`
- For `--screen`: a Wayland desktop with the xdg-desktop-portal ScreenCast API (GNOME, KDE),
  or an X11 session with `xdotool` and `xrandr` (`sudo apt install xdotool x11-xserver-utils`).
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- For the window (`meetingrec gui`): GTK 4 and libadwaita for the system Python,
  `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1`, and `wmctrl` on X11.
- An NVIDIA GPU is strongly recommended. `large-v3` needs about 4 GB of VRAM in int8 and
  runs at about 0.1× real time on a GTX 1060. CPU works, but slowly.
- The [Claude CLI](https://docs.claude.com/en/docs/claude-code), logged in, for summaries.

## Install

```bash
git clone https://github.com/TueJon/meetingrec.git
cd meetingrec
uv sync                    # transcription only
uv sync --extra diarize    # + speaker diarization (PyTorch, ~3 GB)
ln -s "$PWD/meetingrec" ~/.local/bin/meetingrec
meetingrec doctor
```

Diarization uses a gated model. Accept its conditions on
<https://huggingface.co/pyannote/speaker-diarization-community-1>, then run
`uvx hf auth login` once. Without it, the remote speakers show as `Remote`.

The `diarize` extra installs PyTorch from the CUDA 12.6 wheel index. That is the last
one that still supports Pascal GPUs (GTX 10xx).

## Usage

`meetingrec gui` opens a window. **Quick start** records with your last setup;
**Set up recording…** walks through the meeting type, audio sources and optional screen
capture. Choose **Hybrid meeting** when you're in the room and also joined to the call.
It starts with the built-in microphone when Meetingrec can identify one and records
the call on a separate track. You can leave your speakers muted. Check the mic on
the setup page and watch for **Signal detected** on both tracks once recording starts.
Choose **In the room** for microphone-only meetings. The last step picks local or
cloud transcription. Afterwards it opens the minutes, the transcript or the folder, and **Copy for
agent** puts a prompt with the meeting's file paths on the clipboard, ready to paste into a
coding agent. To get
it in the app launcher: `cp meetingrec.desktop ~/.local/share/applications/`.

```bash
meetingrec targets                       # mics, apps playing audio, windows, monitors
meetingrec full standup --app chrome     # only the call app's audio (PID or binary name)
meetingrec full workshop --room          # in person: microphone only, everyone diarized
meetingrec full hybrid --hybrid          # room microphone and separate call audio
meetingrec full kickoff                  # record (Ctrl+C stops), then process
meetingrec full demo --screen window     # also record one window (picker every time)
meetingrec full demo --screen monitor    # record a monitor (picked once, remembered)
meetingrec record customer-call          # record now …
meetingrec process ~/Recordings/meetings/2026-10-08_*   # … process later (many dirs ok)
meetingrec process --summary-only <dir>  # re-run naming, rendering and the summary
meetingrec process --fast <dir>          # large-v3-turbo instead of large-v3
```

### Live hints (experimental)

`--live` transcribes the call while it runs (`large-v3-turbo`, every 5 s, with your
`glossary` as hot words) and lets Claude (through your Claude CLI login) read the last
minutes every 30 s, sooner after a question, date or number. A quick model (`haiku`)
researches read-only in the knowledge base you name (notes, a repo), and
drafts a hint only when it helps right now: an answer, something to mention, a question to
ask, a contradiction with your notes or an open item. A second model (`verify_model`)
opens the source of every draft and drops what is wrong, outdated or already settled in
the call or overruled by a newer note on the same ticket; a draft that is right but too early
is held back until its topic comes up. An answer that quotes its source word for word shows
at once, marked as checking, and goes away again if the check drops it. A hint
is a headline of a few words plus one line of detail, and a hint on a point already shown
replaces that card. The window shows them newest first, with the kind as a coloured label,
the source as a button that opens the note, and thumbs up/down. Everything lands in `live/`
in the meeting directory:

- `transcript.txt` and `hints.md`: the running transcript and the hints that were shown
  (`--events` emits them as `transcript` and `hint` events)
- `record-fixes.md`: notes that disagree with each other or that the meeting made outdated
- `hint-log.jsonl`: every look with its drafts, verdicts, lookups, seconds and cost; `lag`
  is the time from the newest audio the look had read to its result, `shown_at` the call
  time the hints appeared
- `feedback.jsonl`: your thumbs up/down per hint number (the last line per hint counts)
- `review.md`: after `full`, a check of the hints against the final transcript: which
  were useful, late or wrong, and what the notes held that no hint brought up

```bash
meetingrec full sync --app chrome --live --hints-in ~/notes   # hints from ~/notes
meetingrec replay <dir> --speed 2 --hints-in ~/notes          # try it on a past meeting
meetingrec replay <dir> --out /tmp/try --hints-in ~/notes     # … and keep hints and log
meetingrec review-hints <dir> --hints-in ~/notes              # write live/review.md again
```

### Speaker names from the meeting app

With the Chrome extension in `extension/`, recordings of browser calls get the names the
meeting app shows, also without the `diarize` extra. Install it once per Chrome profile:
`chrome://extensions` → Developer mode → Load unpacked → the `extension` folder. After
installing or updating it, reload the meeting page.

| App | Needs |
| --- | --- |
| Microsoft Teams | the web version or its Chrome app |
| Google Meet | – |
| Zoom | the web client, with the participants list open |
| Slack huddles | Slack in the browser |

While recording, the window shows whether the extension sees the call, whom it sees and who
is speaking. The terminal says "Speaker names are coming in" at the first recognized speaker.

Limits: desktop apps cannot be read, and neither can picture-in-picture windows. Only people
visible on the page are seen, and everyone in a meeting room has the room's name. Words can go
to the wrong person when people talk over each other. A stored voiceprint wins over the shown
name.

Name a speaker once and they are recognized in later meetings:

```bash
meetingrec speakers name <dir> SPEAKER_01 "Thomas"
meetingrec process --summary-only <dir>
meetingrec speakers list
meetingrec speakers forget "Thomas"
```

Directories from meetingrec 0.1 (a single mixed `audio.wav`) can be processed too. They
have no separate mic track, so every speaker goes through diarization.

## Configuration

Optional: `~/.config/meetingrec/config.toml`. All keys are optional; the values below
are the defaults unless noted.

```toml
self_name = "Jonas"               # your name in transcripts (default "Ich"/"Me")
language = "auto"                 # or "de", "en", …
timezone = ""                     # IANA name for the summary's calendar; "" = local
glossary = ["Narev", "Keycloak"]  # names + jargon, spelled right (hotwords + summary)
participants = ["Thomas"]         # people who may own action items

[capture]
mic = ""                          # source name; "" = default source
system = ""                       # monitor source; "" = monitor of the default sink
video_fps = 2

[asr]
model = "large-v3"                # alias or any faster-whisper model id / path
fast_model = "large-v3-turbo"
device = "auto"                   # auto | cuda | cpu
engine = "local"                  # local | gemini (Google Cloud, needs `gcloud auth login`)
cloud_project = ""                # "" = the gcloud default project
cloud_location = "eu"             # eu | us | global | a region

[diarization]
enabled = true
max_speakers = 6                  # optional hints (default: not set)

[speakers]
match_threshold = 0.55            # cosine similarity needed to auto-name a voice
match_margin = 0.08               # … and lead over the second-best voiceprint

[summary]
model = ""                        # Claude CLI model alias; "" = CLI default
effort = "medium"
language = "auto"                 # auto | de | en
max_keyframes = 12

[live]
asr_model = "large-v3-turbo"      # fast Whisper for the running transcript
interval = 5                      # seconds between transcript chunks
hint_interval = 30                # longest wait between looks by the hint model
cue_interval = 5                  # wait between looks after a question, date or number
window_minutes = 10               # transcript the hint model sees
model = "haiku"                   # Claude CLI model alias that researches draft hints
effort = "low"
verify_model = "sonnet"           # checks every draft before it is shown; "" = off
verify_effort = "low"
review_model = "sonnet"           # reviews the hints after the meeting; "" = off
workdir = ""                      # knowledge base to research in; "" = current directory
tools = ["Read", "Grep", "Glob"]  # tools the hint model has (add "Bash" with care)
allowed_tools = ["Read", "Grep", "Glob"]  # e.g. "Bash(bin/search:*)" for a search script
notify = false                    # desktop notifications (visible when sharing the screen)
```

List audio sources with `pactl list short sources`.

## Privacy

This tool records conversations. Tell participants and follow your local law.

- Recordings, transcripts and summaries stay under `~/Recordings/meetings/`. The
  summary step sends the transcript, your notes and the selected keyframes to Claude
  through your own Claude CLI login.
- `--live` sends the running transcript to Claude at least every `hint_interval` seconds,
  and hints quote your knowledge base: keep the terminal off a shared screen. The hint
  calls run without your Claude Code user settings and hooks.
- `--screen window` asks for a window every meeting. `--screen monitor` remembers the
  monitor and records everything that appears on it, including notifications. On X11 the
  window is clicked and the monitor typed in the terminal; the monitor is remembered in
  `~/.local/share/meetingrec/x11-monitor` (delete it to choose again).
- The extension reads the names of the people visible in the Teams call and sends them to a
  recorder on this computer. Only who spoke when is stored, in `speaking.jsonl` in the meeting
  directory.
- `--app` records only the chosen process tree. A browser is one app: Teams in Chrome
  brings every Chrome tab's sound along, but not other browsers or apps.
- Voiceprints are biometric data. They are stored in
  `~/.local/share/meetingrec/voices.json` (mode 600) and only ever compared locally.

## Troubleshooting

Run `meetingrec doctor` first. It checks GStreamer elements, audio sources, the
ScreenCast portal, the GPU, cached models, Hugging Face access and the Claude CLI.

- **Transcript misses speech or garbles names**: add the names and jargon to `glossary`.
  Prefer `large-v3` over turbo. Avoid Whisper fine-tunes that do not keep timestamp
  tokens: they can silently skip whole 30 s windows of long recordings.
- **Transcript is a song, or someone else's video**: the system track records everything
  the laptop plays. Use `--app` for calls and `--room` for in-person meetings.
- **"The microphone is delivering no audio"**: it is muted, or the laptop is too busy and
  the mic stalls. The gaps are kept as silence; close heavy jobs or use a USB mic.
- **Your words appear twice**: use a headset. Echo filtering only removes near-identical
  text.
- **Screen picker appears every time with `--screen monitor`**: the stored token is
  single-use and is renewed on every run. If the monitor layout changed, pick again once.

## License

MIT. See [LICENSE](LICENSE). Model weights come with their own licenses: Whisper is
MIT, and pyannote community-1 is CC-BY-4.0, gated.
