"""Olign word timings for each user turn of a LiveKit voice agent.

Olign (https://olewave.com) is a forced aligner for English speech: given a
recording and what was said, it returns where every word starts and ends, how
sure it is of each word, and the pauses between them. TurnAligner keeps the
last few minutes of the user's audio as it reaches the agent's STT, and sends
one user turn at a time to the Olign API with that turn's transcript.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import pathlib
import tempfile
import time
from collections.abc import AsyncIterable, AsyncIterator

from olign import Client, OlignError, Result

from livekit import rtc
from livekit.agents import llm

__version__ = "0.1.0"
__all__ = ["TurnAligner", "Client", "Result", "OlignError"]

logger = logging.getLogger("livekit.plugins.olign")


class TurnAligner:
    """Times the words of each user turn with Olign. Wire it into an Agent twice::

        def stt_node(self, audio, model_settings):
            return Agent.default.stt_node(self, self.aligner.tap(audio), model_settings)

        async def on_user_turn_completed(self, turn_ctx, new_message):
            result = await self.aligner.align_turn(new_message)

    ``client`` defaults to an ``olign.Client`` that reads ``OLIGN_KEY``.
    ``timestamps`` (``"word"`` or ``"phone"``, twice the price), ``word_edges`` and
    ``align_untranscribed`` are the options of the Olign upload. ``keep_s`` is how much
    audio is kept, so the longest turn that can be aligned; ``pad_s`` is the audio kept on
    each side of a turn, so its first and last words are whole; ``timeout_s`` bounds how
    long ``align_turn`` holds up the agent's reply (None: no bound).
    """

    def __init__(self, client: Client | None = None, *, timestamps: str = "word",
                 word_edges: str | None = None, align_untranscribed: bool = False,
                 keep_s: float = 300.0, pad_s: float = 0.4, timeout_s: float | None = 10.0) -> None:
        # A turn takes about a second; olign.Client's default is to poll every 5 s.
        self.client = client or Client(poll_interval=0.5)
        self.options = {"timestamps": timestamps, "word_edges": word_edges,
                        "align_untranscribed": align_untranscribed}
        self.keep_s, self.pad_s, self.timeout_s = keep_s, pad_s, timeout_s
        self._frames: collections.deque[tuple[float, rtc.AudioFrame]] = collections.deque()

    async def tap(self, audio: AsyncIterable[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
        """Pass ``audio`` on unchanged, keeping each frame with the time it arrived."""
        async for frame in audio:
            now = time.time()
            self._frames.append((now, frame))
            while now - self._frames[0][0] > self.keep_s:
                self._frames.popleft()
            yield frame

    def turn_audio(self, message: llm.ChatMessage) -> rtc.AudioFrame | None:
        """The kept audio of the user turn ``message`` transcribes, or None if there is none.
        The session times a turn from its VAD, in ``message.metrics``."""
        m = message.metrics or {}
        start, end = m.get("started_speaking_at"), m.get("stopped_speaking_at")
        if start is None or end is None:
            return None
        lo, hi = start - self.pad_s, end + self.pad_s
        # A frame arrives when its last sample does, so it covers [t - duration, t].
        frames = [f for t, f in self._frames if t >= lo and t - f.duration <= hi]
        return rtc.combine_audio_frames(frames) if frames else None

    async def align_turn(self, message: llm.ChatMessage) -> Result | None:
        """Align the user turn that ``message`` transcribes, as on_user_turn_completed gets it.

        Returns None, and logs why, when the turn has no text or no audio, when Olign
        refuses or fails, or after ``timeout_s``: an exception raised in
        on_user_turn_completed would cost the user the agent's reply.
        """
        text = (message.text_content or "").strip()
        audio = self.turn_audio(message) if text else None
        if audio is None:
            logger.debug("olign: this turn has no transcript or no speech times; not aligned")
            return None
        try:
            # ponytail: on timeout the worker thread keeps polling until the job ends.
            return await asyncio.wait_for(self.align(audio, text), self.timeout_s)
        except (OlignError, OSError, asyncio.TimeoutError) as e:
            logger.warning("olign: turn not aligned: %s", str(e) or type(e).__name__)
            return None

    async def align(self, audio: rtc.AudioFrame, transcript: str | None = None) -> Result:
        """Align any audio, a turn or a clip of your own; without a transcript Olign
        transcribes it first. Raises ``olign.OlignError`` when Olign refuses or fails."""
        return await asyncio.to_thread(self._align, audio.to_wav_bytes(), transcript)

    def _align(self, wav: bytes, transcript: str | None) -> Result:
        with tempfile.TemporaryDirectory() as d:  # olign.Client uploads from a file
            path = pathlib.Path(d, "turn.wav")
            path.write_bytes(wav)
            return self.client.align(path, transcript=transcript, **self.options)
