const OUTLINE = '[data-tid="voice-level-stream-outline"]';
const NAMETAG = '[data-tid="participant-info-nametag"]';
const POLL_MS = 250;
const HEARTBEAT_MS = 5000;

const source = crypto.randomUUID();
let lastSent = "";
let lastSentAt = 0;

function firstLine(element) {
  return (element?.innerText ?? "").split("\n").map((line) => line.trim()).find((line) => line && !/^\d+$/.test(line));
}

function tileName(outline) {
  const tile = outline.parentElement;
  const stream = outline.closest("[data-stream-type][data-tid]")?.dataset.tid;
  const label = outline.closest("[aria-label]")?.getAttribute("aria-label").split(",")[0].trim();
  return firstLine(tile.querySelector(NAMETAG)) ?? firstLine(tile) ?? (stream?.includes(" ") ? stream : label);
}

// Teams draws the speaking outline as ::before and fades it out while the person is silent.
function isSpeaking(outline) {
  return Number.parseFloat(getComputedStyle(outline, "::before").opacity) > 0.5;
}

function poll() {
  const outlines = [...document.querySelectorAll(OUTLINE)];
  if (!outlines.length && !lastSent) return;
  const speaking = [...new Set(outlines.filter(isSpeaking).map(tileName).filter(Boolean))].sort();
  const state = JSON.stringify(speaking);
  const now = Date.now();
  if (state === lastSent && now - lastSentAt < HEARTBEAT_MS) return;
  lastSent = outlines.length ? state : "";
  lastSentAt = now;
  chrome.runtime.sendMessage({ source, at: now, speaking }).catch(() => {});
}

const timer = setInterval(() => {
  if (chrome.runtime?.id) poll();
  else clearInterval(timer); // the extension was reloaded; the new copy takes over
}, POLL_MS);
