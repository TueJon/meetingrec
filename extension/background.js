const RECORDER = "http://127.0.0.1:47811/speaking";

chrome.runtime.onMessage.addListener((snapshot, _sender, respond) => {
  fetch(RECORDER, { method: "POST", body: JSON.stringify(snapshot) })
    .catch(() => {}) // no recording is running
    .finally(() => respond());
  return true;
});
