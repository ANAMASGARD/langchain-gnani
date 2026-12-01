"""Opt-in real browser conversation using two recordings as the microphone source."""

import base64
import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.getenv("GNANI_BROWSER_URL"),
        reason="set GNANI_BROWSER_URL to a running local demo and GNANI_TEST_OUTPUT to recordings",
    ),
]

# Replace the microphone device only. The real worklet, sockets, agent and playback run in the browser.
MIC = """
(() => {
  const probe = window.probe = {played: 0, interrupted: 0, active: new Set()};
  const originalStart = AudioBufferSourceNode.prototype.start;
  const originalStop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.start = function (...args) {
    if (!this.fixture) {
      probe.played++;
      probe.active.add(this);
      this.addEventListener("ended", () => probe.active.delete(this));
    }
    return originalStart.apply(this, args);
  };
  AudioBufferSourceNode.prototype.stop = function (...args) {
    if (!this.fixture && probe.active.has(this)) probe.interrupted++;
    return originalStop.apply(this, args);
  };
  navigator.mediaDevices.getUserMedia = async () => {
    const ctx = new AudioContext();
    await ctx.resume();
    const dest = ctx.createMediaStreamDestination();
    window.feedRecording = async (encoded) => {
      const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
      const source = ctx.createBufferSource(); source.fixture = true;
      source.buffer = await ctx.decodeAudioData(bytes.buffer);
      source.connect(dest); source.start();
    };
    return dest.stream;
  };
})();
"""


def test_two_spoken_turns_and_interruption():
    browser_api = pytest.importorskip("playwright.sync_api")
    path = Path(os.environ["GNANI_TEST_OUTPUT"])
    clips = [
        base64.b64encode((path / name).read_bytes()).decode()
        for name in ("v2.5.wav", "v3.0.wav")
    ]
    with browser_api.sync_playwright() as driver:
        browser = driver.chromium.launch(
            executable_path=os.getenv("GNANI_CHROME") or None,
            args=[
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-device-for-media-stream",
            ],
        )
        try:
            page = browser.new_page()
            page.set_default_timeout(90000)
            page.add_init_script(MIC)
            page.goto(os.environ["GNANI_BROWSER_URL"])
            page.get_by_role("button", name="Start conversation").click()
            page.wait_for_function(
                "document.querySelector('#status').textContent === 'Listening'"
            )
            page.evaluate("data => window.feedRecording(data)", clips[0])
            page.wait_for_function("window.probe.active.size > 0")
            page.evaluate("data => window.feedRecording(data)", clips[1])
            page.wait_for_function(
                "document.querySelectorAll('[data-role=You]').length >= 2"
            )
            page.wait_for_function(
                "document.querySelectorAll('[data-role=Assistant]').length >= 2 && window.probe.played >= 2"
            )
            assert page.evaluate("window.probe.interrupted") > 0
            page.get_by_role("button", name="End conversation").click()
            assert page.get_by_role("status").inner_text() == "Microphone off"
        finally:
            browser.close()
