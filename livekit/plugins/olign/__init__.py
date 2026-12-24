"""Olign word timings for each user turn of a LiveKit voice agent.

Olign (https://olewave.com) is a forced aligner for English speech: given a
recording and what was said, it returns where every word starts and ends, how
sure it is of each word, and the pauses between them. Without a transcript it
transcribes first. The plugin uses Olign two ways:

- ``STT`` is the session's speech-to-text, as OpenAI's Whisper can be: each turn
  is transcribed and aligned in one job, so every word comes with its times.
- ``ForcedAligner`` runs beside another STT. It keeps the last few minutes of the
  user's audio and sends one turn at a time with that STT's transcript.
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
from olign.errors import ConnectionFailedError

from livekit import rtc
from livekit.agents import (NOT_GIVEN, APIConnectionError, APIConnectOptions, APIError,
                            APIStatusError, APITimeoutError, LanguageCode, NotGivenOr, llm, stt,
                            utils)
from livekit.agents.types import TimedString

__version__ = "0.3.1"
__all__ = ["STT", "ForcedAligner", "Client", "Result", "OlignError"]

logger = logging.getLogger("livekit.plugins.olign")

# Olign takes about a second on a short turn, and each status request about 0.3 s, so a
# short wait between polls matters (olign.Client's default is 5 s, for long recordings).
POLL_S = 0.1


def _align_wav(client: Client, wav: bytes, transcript: str | None, options: dict) -> Result:
    with tempfile.TemporaryDirectory() as d:  # olign.Client uploads from a file
        path = pathlib.Path(d, "turn.wav")
        path.write_bytes(wav)
        return client.align(path, transcript=transcript, **options)


class STT(stt.STT):
    """Olign as the session's STT. The session's VAD cuts each user turn, and Olign
    transcribes and aligns it in one job, so every word comes with its start, end and
    score::

        session = AgentSession(stt=olign.STT(), vad=silero.VAD.load(), ...)

    It does not stream: the job starts when the user stops and took 2.7 s for a 4.5 s
    turn in our test, before the agent can reply. English only. ``word_edges`` is the
    Olign upload's option; ``client`` defaults to an ``olign.Client`` that reads
    ``OLIGN_KEY``. A call is bounded by ``conn_options.timeout`` (LiveKit's default, 10 s).
    """

    def __init__(self, client: Client | None = None, *, word_edges: str | None = None) -> None:
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=False, interim_results=False, aligned_transcript="word"))
        self.client = client or Client(poll_interval=POLL_S)
        self.options = {"word_edges": word_edges}

    @property
    def model(self) -> str:
        return "olign"

    @property
    def provider(self) -> str:
        return "Olewave"

    async def _recognize_impl(self, buffer: utils.AudioBuffer, *,
                              language: NotGivenOr[str] = NOT_GIVEN,
                              conn_options: APIConnectOptions) -> stt.SpeechEvent:
        audio = utils.merge_frames(buffer)
        try:
            # ponytail: on timeout the worker thread keeps polling until the job ends.
            result = await asyncio.wait_for(asyncio.to_thread(
                _align_wav, self.client, audio.to_wav_bytes(), None, self.options),
                conn_options.timeout)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except (ConnectionFailedError, OSError) as e:
            raise APIConnectionError(str(e)) from e
        except OlignError as e:
            if e.status:  # LiveKit retries 408, 429 and 5xx, not other 4xx
                raise APIStatusError(str(e), status_code=e.status, body=e.body) from e
            raise APIError(str(e), retryable=False) from e  # the job failed on this audio
        words = [w for w in result.words if w.timed]
        scores = [w.score / 100 for w in words if w.score is not None]
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT, request_id=result.job_id or "",
            alternatives=[stt.SpeechData(
                language=LanguageCode("en"), text=result.text,
                start_time=words[0].begin if words else 0.0,
                end_time=words[-1].end if words else 0.0,
                confidence=sum(scores) / len(scores) if scores else 0.0,
                words=[TimedString(w.word, start_time=w.begin, end_time=w.end,
                                   confidence=NOT_GIVEN if w.score is None else w.score / 100)
                       for w in words])],
            recognition_usage=stt.RecognitionUsage(audio_duration=audio.duration))


class ForcedAligner:
    """Force-aligns each user turn with Olign, using the transcript of any STT. Wire it
    into an Agent twice::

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
        self.client = client or Client(poll_interval=POLL_S)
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
        return await asyncio.to_thread(_align_wav, self.client, audio.to_wav_bytes(),
                                       transcript, self.options)
