"""ForcedAligner cuts the right frames out of the session's audio, and a failing Olign call
never raises into on_user_turn_completed (which would cost the user the agent's reply)."""

import array
import asyncio
import io
import time
import wave

import olign
from livekit import rtc
from livekit.agents import llm

from livekit.plugins.olign import ForcedAligner

T0 = 1000.0


class FakeClient:
    def __init__(self, fail: bool = False):
        self.calls, self.fail = [], fail

    def align(self, path, transcript=None, **options):
        if self.fail:
            raise olign.PaymentRequiredError("out of credits", 402)
        self.calls.append((path.read_bytes(), transcript, options))
        return "RESULT"


def feed(aligner: ForcedAligner, monkeypatch) -> None:
    """Ten 100 ms frames, frame i arriving at T0 + 0.1 (i + 1), every sample of it equal to i."""
    clock = iter(T0 + 0.1 * (i + 1) for i in range(10))
    monkeypatch.setattr(time, "time", lambda: next(clock))

    async def frames():
        for i in range(10):
            yield rtc.AudioFrame(array.array("h", [i] * 1600).tobytes(), 16000, 1, 1600)

    async def drain():
        return [f async for f in aligner.tap(frames())]

    assert len(asyncio.run(drain())) == 10  # passed on unchanged
    monkeypatch.undo()


def turn(start=None, end=None, text="what is better"):
    metrics = {} if start is None else {"started_speaking_at": start, "stopped_speaking_at": end}
    return llm.ChatMessage(role="user", content=[text], metrics=metrics)


def test_turn_is_cut_from_the_kept_audio(monkeypatch):
    client = FakeClient()
    aligner = ForcedAligner(client, timestamps="phone", pad_s=0.1)
    feed(aligner, monkeypatch)
    # speech 0.43-0.67 s, padded to 0.33-0.77 s: frames 3 to 7 overlap it
    assert asyncio.run(aligner.align_turn(turn(T0 + 0.43, T0 + 0.67))) == "RESULT"
    wav, transcript, options = client.calls[0]
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getframerate(), w.getnchannels()) == (16000, 1)
        samples = array.array("h", w.readframes(w.getnframes()))
    assert sorted(set(samples)) == [3, 4, 5, 6, 7] and len(samples) == 5 * 1600
    assert transcript == "what is better" and options["timestamps"] == "phone"


def test_unalignable_turns_return_none(monkeypatch):
    client = FakeClient()
    aligner = ForcedAligner(client)
    feed(aligner, monkeypatch)
    assert asyncio.run(aligner.align_turn(turn())) is None  # no speech times (no VAD)
    assert asyncio.run(aligner.align_turn(turn(T0 + 0.4, T0 + 0.6, text=" "))) is None
    assert asyncio.run(aligner.align_turn(turn(T0 + 50, T0 + 51))) is None  # no audio kept then
    assert client.calls == []
    aligner.client = FakeClient(fail=True)
    assert asyncio.run(aligner.align_turn(turn(T0 + 0.4, T0 + 0.6))) is None  # logged, not raised
