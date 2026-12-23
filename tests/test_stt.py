"""olign.STT turns one Olign job into LiveKit's final transcript, and Olign's errors into
the LiveKit errors that decide whether LiveKit retries the call."""

import array
import asyncio

import olign
import olign.errors
import pytest
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIError, APIStatusError, stt

from livekit.plugins.olign import STT

JOB = {"job_id": "j1", "result": {"words": [
    {"word": "what", "begin": 0.40, "end": 0.62, "score": 90},
    {"word": "is", "begin": 0.62, "end": 0.70, "score": 70},
    {"word": "[noise]", "begin": 0.70, "end": 0.90, "annotation": True},
]}}
ONE_SECOND = rtc.AudioFrame(array.array("h", [0] * 16000).tobytes(), 16000, 1, 16000)
NO_RETRY = APIConnectOptions(max_retry=0)


class FakeClient:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def align(self, path, transcript=None, **options):
        if self.error:
            raise self.error
        self.calls.append((transcript, options))
        return olign.Result.from_dict(JOB)


def test_one_job_is_one_final_transcript():
    client = FakeClient()
    ev = asyncio.run(STT(client, word_edges="audible").recognize(ONE_SECOND, conn_options=NO_RETRY))
    assert client.calls == [(None, {"word_edges": "audible"})]  # no transcript: Olign transcribes
    assert ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.request_id == "j1"
    d = ev.alternatives[0]
    assert d.text == "what is" and (d.start_time, d.end_time) == (0.40, 0.70)
    assert [(w, w.start_time, w.end_time, w.confidence) for w in d.words] == [
        ("what", 0.40, 0.62, 0.9), ("is", 0.62, 0.70, 0.7)]
    assert d.confidence == pytest.approx(0.8) and ev.recognition_usage.audio_duration == 1.0


@pytest.mark.parametrize("error, kind, retryable", [
    (olign.PaymentRequiredError("out of credits", 402), APIStatusError, False),
    (olign.errors.UsageLimitError("slow down", 429), APIStatusError, True),
    (olign.errors.JobFailedError("j1", "no speech"), APIError, False),
    (olign.errors.ConnectionFailedError("unreachable"), APIConnectionError, True),
])
def test_olign_errors_become_livekit_errors(error, kind, retryable):
    with pytest.raises(APIError) as e:
        asyncio.run(STT(FakeClient(error)).recognize(ONE_SECOND, conn_options=NO_RETRY))
    assert type(e.value) is kind and e.value.retryable is retryable
