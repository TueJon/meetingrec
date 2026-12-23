// Each reader returns { call, people, speaking } from what its meeting page shows.
const POLL_MS = 250;
const HEARTBEAT_MS = 5000;

const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const unique = (names) => [...new Set(names.filter(Boolean))].sort();

function firstLine(element) {
  return (element?.innerText ?? "").split("\n").map((line) => line.trim()).find((line) => line && !/^\d+$/.test(line));
}

// tiles: [{ name, speaking }]
function state(call, tiles) {
  return { call, people: unique(tiles.map((t) => t.name)), speaking: unique(tiles.filter((t) => t.speaking).map((t) => t.name)) };
}

// Teams draws the speaking ring as ::before of an outline every remote tile has, and makes it
// transparent while the person is silent.
function readTeams() {
  const container = "video-item-container-";
  const tiles = all('[data-tid="voice-level-stream-outline"]').map((outline) => {
    const tile = outline.parentElement;
    const item = outline.closest(`[data-tid^="${container}"]`)?.dataset.tid.slice(container.length);
    const label = outline.closest("[aria-label]")?.getAttribute("aria-label").split(",")[0].trim();
    return {
      name: item || firstLine(tile.querySelector('[data-tid="participant-info-nametag"]')) || firstLine(tile) || label,
      speaking: Number.parseFloat(getComputedStyle(outline, "::before").opacity) > 0.5,
    };
  });
  return state(tiles.length > 0 || document.querySelector("#hangup-button") !== null, tiles);
}

// Meet has no stable marker for speaking. Its level meter changes classes several times a second
// inside the tile of whoever speaks, and tiles are otherwise quiet.
const METER_WINDOW_MS = 1200;
const METER_START = 3;
const METER_KEEP = 2;
const meters = new Map(); // participant id -> { changes: [ms], speaking }

function watchMeet() {
  new MutationObserver((changes) => {
    for (const { target } of changes) {
      const id = target.closest("[data-participant-id]")?.dataset.participantId;
      if (!id) continue;
      if (!meters.has(id)) meters.set(id, { changes: [], speaking: false });
      meters.get(id).changes.push(Date.now());
    }
  }).observe(document, { subtree: true, attributes: true, attributeFilter: ["class"] });
}

function meterRuns(id) {
  const meter = meters.get(id);
  if (!meter) return false;
  meter.changes = meter.changes.filter((at) => Date.now() - at < METER_WINDOW_MS);
  meter.speaking = meter.changes.length >= (meter.speaking ? METER_KEEP : METER_START);
  return meter.speaking;
}

function readMeet() {
  const self = document.querySelector("[data-self-name]")?.closest("[data-participant-id]")?.dataset.participantId;
  const byId = Map.groupBy(all("[data-participant-id]"), (element) => element.dataset.participantId);
  const others = [...byId].filter(([id]) => id !== self);
  const tiles = others.map(([id, elements]) => ({
    name: elements.map((e) => firstLine(e.querySelector("span.notranslate")) || e.getAttribute("aria-label")).find(Boolean),
    speaking: meterRuns(id),
  }));
  return state(byId.size > 0, tiles);
}

// The Zoom web client shows speaking per person only in the participants list, which has to be open.
function readZoom() {
  const rows = all(".participants-li").map((row) => ({
    text: firstLine(row.querySelector(".participants-item__display-name")) || "",
    label: row.getAttribute("aria-label") || "",
    speaking: row.querySelector(".participants-icon__voip-speaking-icon") !== null,
  }));
  const others = rows.filter((row) => !/\((?:[^)]*,\s*)?(?:me|ich)\)/i.test(row.label + row.text));
  const tiles = others.map(({ text, label, speaking }) => ({ name: (text || label.split(",")[0]).replace(/\s*\([^)]*\)?$/, ""), speaking }));
  return state(rows.length > 0 || document.querySelector("#wc-footer") !== null, tiles);
}

function readSlack() {
  const peers = all(".p-huddle_peer_tile");
  const tiles = peers
    .filter((tile) => !tile.id.includes("-self_"))
    .map((tile) => ({
      name: tile.getAttribute("aria-label")?.match(/^View (.+)'s profile$/)?.[1] || firstLine(tile),
      speaking: tile.querySelector(".p-huddle_peer_tile__overlay--active_speaker") !== null,
    }));
  return state(peers.length > 0, tiles);
}

const APPS = [
  { app: "Teams", host: /(^|\.)teams\.(microsoft\.com|cloud\.microsoft|live\.com)$/, read: readTeams },
  { app: "Google Meet", host: /^meet\.google\.com$/, read: readMeet, watch: watchMeet },
  { app: "Zoom", host: /(^|\.)zoom\.us$/, read: readZoom },
  { app: "Slack", host: /^app\.slack\.com$/, read: readSlack },
];

// Slack huddles and Teams pop-outs are about:blank windows, which keep the origin of their opener.
const { app, read, watch } = APPS.find(({ host }) => host.test(new URL(self.origin).hostname));
const source = crypto.randomUUID();
let lastSent = "";
let lastSentAt = 0;

function poll() {
  const seen = read();
  if (!seen.call && !lastSent) return;
  const current = JSON.stringify(seen);
  const now = Date.now();
  if (current === lastSent && now - lastSentAt < HEARTBEAT_MS) return;
  lastSent = seen.call ? current : "";
  lastSentAt = now;
  chrome.runtime.sendMessage({ source, app, at: now, ...seen }).catch(() => {});
}

watch?.();
const timer = setInterval(() => {
  if (chrome.runtime?.id) poll();
  else clearInterval(timer); // the extension was reloaded; reloading the page starts the new copy
}, POLL_MS);
