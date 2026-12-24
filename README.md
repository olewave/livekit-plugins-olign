# livekit-plugins-olign

Word timings for what the user says to a [LiveKit](https://docs.livekit.io/agents/)
voice agent, from [Olign](https://olewave.com), Olewave's speech recognition and forced
alignment API for English.

Olign transcribes speech and times every word by forced alignment. It also aligns a
transcript you already have, from your own text or from another STT. Every word gets its
start and end time and a confidence score. On request every phone gets them too. A
speaking coach or a reading tutor can then react to how fast the user speaks and where
they pause.

There are two ways to use it:

| | Code | What you get |
|---|---|---|
| [As the STT](#as-the-stt) | `AgentSession(stt=olign.STT(), ...)` | Olign transcribes each turn and times every word, in one job. |
| [Beside another STT](#beside-another-stt-forcedaligner) | `olign.ForcedAligner()` in your `Agent` | Your STT keeps its speed. Olign times the words of its transcript. |

## Install

```bash
pip install livekit-plugins-olign
```

Create an API key under **Profile → API keys** at
[dashboard.olewave.com](https://dashboard.olewave.com) (a new account starts with free
credits) and put it in `OLIGN_KEY`.

## As the STT

`olign.STT` is the session's speech-to-text, as OpenAI's Whisper can be. The session's
VAD cuts each user turn, and Olign transcribes and aligns it in one job.

```python
from livekit.agents import AgentSession
from livekit.plugins import olign, silero

session = AgentSession(
    stt=olign.STT(),        # reads OLIGN_KEY
    vad=silero.VAD.load(),  # needed: Olign takes whole turns, not a stream
    llm=..., tts=...,
)
```

Every word of the final transcript comes with its times, in `SpeechData.words`. Each word
is a `TimedString` with `start_time` and `end_time` in seconds from the start of the turn's
audio, and `confidence` from 0 to 1. To read them, wrap `stt_node` in your `Agent`:

```python
from livekit.agents import Agent, stt


class Coach(Agent):
    async def stt_node(self, audio, model_settings):
        async for ev in Agent.default.stt_node(self, audio, model_settings):
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                self.last_words = ev.alternatives[0].words
            yield ev
```

It does not stream. The job starts when the user stops talking and took 2.7 s for a
4.5 s turn in our test, so the agent replies that much later than with a streaming STT.
Choose it when the timings matter more than a fast reply. When both matter, keep a
streaming STT and use `ForcedAligner` beside it.

`STT(client=None, *, word_edges=None)` takes the same `client` and `word_edges` as
[`ForcedAligner`](#options). Errors become LiveKit's `APIError` types, so LiveKit retries
a call that may pass next time (a timeout, a lost connection, `429`, `5xx`) and not one
that cannot (no credits left, a bad key). A call is bounded by LiveKit's
`conn_options.timeout`, 10 s by default.

## Beside another STT: ForcedAligner

`ForcedAligner` goes into your `Agent` in two places. `tap` keeps the last few minutes of
the user's audio on its way to the STT, unchanged. `align_turn` cuts one turn out of it
and sends it to Olign with that turn's transcript.

```python
from livekit.agents import Agent
from livekit.plugins import olign


class Coach(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a friendly speaking coach. ...")
        self.olign = olign.ForcedAligner()  # reads OLIGN_KEY

    def stt_node(self, audio, model_settings):
        return Agent.default.stt_node(self, self.olign.tap(audio), model_settings)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        result = await self.olign.align_turn(new_message)
        if result is None:
            return
        words = [w for w in result.words if w.timed]
        if len(words) < 2:
            return
        rate = 60 * len(words) / (words[-1].end - words[0].begin)
        pauses = [round(p.seconds, 1) for p in result.pauses[1:-1] if p.seconds >= 0.5]
        unsure = [w.word for w in words if w.score is not None and w.score < 60]
        turn_ctx.add_message(role="system", content=(
            f"Timing of that turn: {rate:.0f} words per minute, pauses of {pauses} s, "
            f"words worth a second look: {unsure}."))
```

The session needs a VAD (for example `silero.VAD.load()`), because the turn's start
and end times come from it. `result` is an
[`olign.Result`](https://github.com/olewave/olign-client#python): `words` (each with
`begin`, `end`, `score` and, with `timestamps="phone"`, its `phones`), `pauses` and
`phrases`. Times are seconds from the start of the clip, which starts `pad_s` (0.4 s)
before the user did. `score` is how sure Olign is of a word's timing, from 0 to 100. It
is not a pronunciation grade.

`align_turn` holds up the agent's reply while it runs, one to two seconds for a short turn,
since Olign only aligns the transcript it is given.
If the agent does not need the timings to reply, run it in the background and send the
result where you need it, such as your own store or the frontend:

```python
    async def on_user_turn_completed(self, turn_ctx, new_message):
        task = asyncio.create_task(self.report(new_message))
        self.tasks.add(task)  # keep a reference until it is done
        task.add_done_callback(self.tasks.discard)
```

### Options

`ForcedAligner(client=None, *, timestamps="word", word_edges=None, align_untranscribed=False, keep_s=300, pad_s=0.4, timeout_s=10)`

| option | what it does |
|---|---|
| `client` | An `olign.Client`, for a key or base URL of your own. The default reads `OLIGN_KEY` and polls every 0.1 s. |
| `timestamps` | `"word"`, or `"phone"` for each word's phones too, at twice the price. |
| `word_edges` | `"audible"` to time words as a listener hears them, for clean recordings. |
| `align_untranscribed` | Also align speech the transcript left out, such as fillers. Olign ignores it for clips of 15 s or less, which is most turns. |
| `keep_s` | Seconds of audio kept, so the longest turn that can be aligned. |
| `pad_s` | Audio kept on each side of the turn, so its first and last words are whole. |
| `timeout_s` | How long `align_turn` may hold up the reply. `None` waits for as long as the job takes. |

`align_turn` never raises. If a turn has no transcript or no audio, Olign refuses it
(no credits left, a bad key) or the call takes longer than `timeout_s`, it logs a
warning on the `livekit.plugins.olign` logger and returns `None`. An exception in
`on_user_turn_completed` would make LiveKit skip the agent's reply. To handle the errors
yourself, call `await aligner.align(aligner.turn_audio(new_message), transcript)`, which
raises `olign.OlignError`. `align` also takes any `rtc.AudioFrame` of your own.

## Cost

Olign bills each recording by its length, at least 10 s per recording, whether or not
it gets a transcript. So every turn costs at least 0.5 credits during the launch promotion, and 1,000 credits are $1.
`timestamps="phone"` doubles that. The `X-Credits-*` headers and the dashboard show what
has been spent.

## Limits

- **Speech-to-speech models** (an `llm.RealtimeModel` with no separate STT) do not run
  `stt_node`, so there is no audio to tap and no STT to replace.
- **`olign.STT` has no interim transcripts.** The session's VAD still detects when the
  user interrupts the agent.
- **English only**, as Olign is.
- With `timeout_s`, a job that runs past the timeout keeps polling in a worker thread
  until it ends.

## Recordings at a URL: the Olign MCP server

To let the agent's LLM align a recording that sits at a URL, such as a podcast episode
or a call recording, give the session Olign's MCP server. No plugin is needed.

```python
import os

from livekit.agents import AgentSession, mcp

session = AgentSession(
    ...,
    mcp_servers=[mcp.MCPServerHTTP(
        "https://api.olewave.com/olign/mcp",
        headers={"Authorization": f"Bearer {os.environ['OLIGN_KEY']}"},
        client_session_timeout_seconds=100,
    )],
)
```

Keep `client_session_timeout_seconds` near 100. LiveKit's default of 5 s is shorter than
an `align` call, which waits up to 45 s for its result.

## Develop

```bash
pip install -e . pytest
pytest -q tests          # the STT and the turn cutting, against a fake Olign client
```

## License

Apache 2.0, by Olewave, LLC.
