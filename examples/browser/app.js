const start = document.querySelector("#start"), stop = document.querySelector("#stop");
const status = document.querySelector("#status"), messages = document.querySelector("#messages");
let session;

function clearPlayback(s) {
  for (const source of s.playing) {
    try { source.stop(); } catch {}
  }
  s.playing.clear();
  s.next = 0;
}
function end(s, message) {
  if (session !== s) return;
  session = undefined;
  clearPlayback(s);
  s.ws?.close();
  s.mic?.getTracks().forEach(track => track.stop());
  s.node?.disconnect();
  if (s.ctx && s.ctx.state !== "closed") s.ctx.close();
  start.disabled = false;
  stop.disabled = true;
  status.textContent = message;
}
function line(s, role, text) {
  const last = messages.lastElementChild;
  if (role === "Assistant" && last?.dataset.turn === String(s.turn) && last.dataset.role === role) {
    last.append(document.createTextNode(" " + text));
    return;
  }
  const item = document.createElement("li"), name = document.createElement("strong");
  item.dataset.turn = String(s.turn); item.dataset.role = role;
  name.textContent = role; item.append(name, document.createTextNode(text)); messages.append(item);
}
function playback(s, data) {
  const view = new DataView(data);
  if (data.byteLength < 6 || view.getUint32(0) !== s.turn) return;
  const count = (data.byteLength - 4) >> 1;
  const buffer = s.ctx.createBuffer(1, count, 16000), samples = buffer.getChannelData(0);
  for (let i = 0; i < count; i++) samples[i] = view.getInt16(4 + i * 2, true) / 32768;
  const source = s.ctx.createBufferSource();
  source.buffer = buffer; source.connect(s.ctx.destination);
  s.playing.add(source); source.onended = () => s.playing.delete(source);
  s.next = Math.max(s.ctx.currentTime + 0.015, s.next);
  source.start(s.next); s.next += buffer.duration;
}
start.onclick = async () => {
  const s = {turn: 0, playing: new Set(), next: 0, ready: false};
  session = s; start.disabled = true; stop.disabled = false; messages.replaceChildren();
  status.textContent = "Connecting microphone…";
  try {
    s.ctx = new AudioContext(); await s.ctx.resume();
    const mic = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
    if (session !== s) { mic.getTracks().forEach(t => t.stop()); return; }
    s.mic = mic;
    await s.ctx.audioWorklet.addModule("/audio.js");
    if (session !== s) return;
    s.node = new AudioWorkletNode(s.ctx, "microphone-frames");
    const silent = s.ctx.createGain(); silent.gain.value = 0;
    s.ctx.createMediaStreamSource(mic).connect(s.node).connect(silent).connect(s.ctx.destination);
    s.ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/voice");
    s.ws.binaryType = "arraybuffer";
    s.node.port.onmessage = ({data}) => {
      if (s.ready && s.ws.readyState === WebSocket.OPEN) {
        if (s.ws.bufferedAmount > 128 * 1024) { end(s, "Connection too slow. Start a new conversation."); return; }
        s.ws.send(data);
      }
    };
    s.ws.onmessage = ({data}) => {
      if (session !== s) return;
      if (typeof data !== "string") { playback(s, data); return; }
      const event = JSON.parse(data);
      if (event.type === "ready") { s.ready = true; status.textContent = "Listening"; }
      if (event.type === "interrupt") { s.turn = event.turn; clearPlayback(s); status.textContent = "Listening"; }
      if (event.turn !== undefined && event.turn !== s.turn) return;
      if (event.type === "user") { line(s, "You", event.text); status.textContent = "Thinking"; }
      if (event.type === "assistant") { line(s, "Assistant", event.text); status.textContent = "Speaking"; }
      if (event.type === "done") status.textContent = "Listening";
      if (event.type === "error") { status.textContent = event.text; s.error = event.text; }
    };
    s.ws.onclose = () => end(s, s.error || "Connection closed");
    s.ws.onerror = () => end(s, "Could not connect to the voice server");
  } catch (error) { end(s, error.message || "Could not open the microphone"); }
};
stop.onclick = () => session && end(session, "Microphone off");
window.addEventListener("pagehide", () => session && end(session, "Microphone off"));
