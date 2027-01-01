# MiniCPM-o 5.5: tools in live conversations

While it listens and speaks (full duplex), it thinks and calls tools without a word, and says what they have found: `tools` at `/v1/realtime`, `pyroclast duplex --tools FILE`, and a clock, a timer and notes on the page with a microphone (`tools/duplex_live.py`).
[How to use it](../../USAGE.md#live-conversations). Conversations without tools: [the day before](../2026-12-31-minicpm-o-duplex/README.md).

**Machine:** Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried. `serve --voice on`, everything else as it is by default. All tests are in English.

## Is it fast enough?

A second of the conversation now also has the tokens the model writes in silence: at most 45 while it listens and 25 while it speaks. They come behind the spoken part, so the voice never waits for them. [`tools/duplex_bench.py --tools`](../../../tools/duplex_bench.py) played the
authors' example (30 s: "Tell me how many spectators are there whenever the camera view flips to show the audience directly", with the film and three tools) again and again for ten minutes, as fast as it happens ([script](raw/longtools.sh)):

| Ten minutes, 600 seconds each, a picture every second | Within a second | Half of them | 95 of 100 | The slowest | A call is there after its second (half, the latest) | Gaps in the sound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4_K_M](raw/ten-minutes-tools-Q4_K_M.txt) | 600 | 190 ms | 479 ms | 697 ms | 336 ms, 412 ms | 0 |
| [Q8_0](raw/ten-minutes-tools-Q8_0.txt) | 600 | 346 ms | 859 ms | 923 ms | 647 ms, 843 ms | 0 |

- **Q8_0 has no time left:** after 850 ms a second is ended, and the thought or call goes on in the next one. That happened in at least one second of twenty here, and a call then takes a second longer. Q4_K_M never came near that.
- **A long result:** one of 2,100 tokens was read in a second of 483 ms (Q4_K_M) and 873 ms (Q8_0). The limit is 4,096 tokens; those were not timed.
- The next sound came 1.0 s after a result (half of them; the latest after 1.8 s). The result is sent at once here; a real tool takes longer.

## Is it right?

**The authors' example** expects `count` when the audience is shown, at 9 s and at 21 s, with a target like "spectators", and no other tool. In one run Pyroclast called it [in the seconds that begin at 9 and 21 s](raw/example-Q4_K_M.txt), and so did [llama.cpp-omni](raw/example-reference.txt), both for "spectators in the audience", and
both said "thirteen", as the tool had told them. In the ten minutes above the two are due 40 times: with both files there were 40 calls, all of them right, none damaged and none too many. The recording is 0.3 s longer than the film there, so that the question comes later and later against the
pictures; the first call of a round then waits for its end, up to five seconds.

**Against the reference** on the same words, as [the day before](../2026-12-31-minicpm-o-duplex/README.md#is-it-right) (llama.cpp-omni's server on the processor, the same Q4_K_M file, always the likeliest token, [all numbers](raw/against-reference.txt)):

| | The same likeliest token | Mean KL over the 8 best |
| --- | ---: | ---: |
| Spoken words | 38 of 40 | 0.0056 |
| Silent tokens | 109 of 112 | 0.0058 |

Of 23 decisions to listen or to speak 22 were the same; the other is a close call (0.27 there, 0.32 here, the line is at 0.3). The five other tokens are close calls, too. One thing is different on purpose: the authors' Python reads the description of the tools in three parts, their C++ as one, which
makes one token less. Pyroclast follows the Python.

**Which token may follow which** is the same as in the authors' `ProtocolFsm` for all 2,132 ways of up to seven silent tokens ([script](raw/fsm.py); a unit test).

**Without tools** nothing has changed: of two recordings (41 and 33 s, always the likeliest token) the first gives the same words as with the version before. In the second, one of two runs is word for word the same as one of three runs of the version before; the others differ from it
in two to four seconds, as those three do among themselves, because the processor and the card round differently and some words are close calls.

**Hard cases**, all in `tools/server_test.py --only-live` ([Q4_K_M](raw/server-test-live-Q4_K_M.txt), [Q8_0](raw/server-test-live-Q8_0.txt)): a result that holds control tokens as text, one for a call that does not exist or has one already, one that is too long, an event nobody has asked about, an
interruption while a call is open, a client that vanishes with one, and a call that goes on while the oldest seconds are forgotten. That test found a crash, when the steps ran out just behind the end of a call.

**Everything else** on this version:

- **`tools/server_test.py`** with eyes, ears, voice and two recordings: all 85 checks with [Q4_K_M](raw/server-test-Q4_K_M.txt) and with [Q8_0](raw/server-test-Q8_0.txt), 18 of them about live conversations. In the first run with Q4_K_M "drafted tokens reported" failed: this model has no draft model and
  only guesses text that repeats, and that answer held none. The check now asks for text that does. The check that failed with Q8_0 [the day before](../2026-12-31-minicpm-o-duplex/README.md#is-it-right) passed this time; it still depends on what the model says.
- **`check`** with [Q4_K_M](raw/check-Q4_K_M.txt) at 60, 2040 and 5000 and with [Q8_0](raw/check-Q8_0.txt) at 60 and 2040: 12 of 12, identical to the last bit.
- **`same --at 5000`** with the voice loaded, temperatures 0, 0.7 and 1: identical ([Q4_K_M](raw/same-Q4_K_M.txt) 200 tokens, [Q8_0](raw/same-Q8_0.txt) 150). Its speeds mean nothing: a compiler was running.
- **`cargo test --release`** with all kernels for gfx1100: 398 passed.
- **Other models:** no file in `kernels/` was changed.
- **A person with a microphone** talked to it for 84 s through `tools/duplex_live.py` with its three tools (Q4_K_M) and found that it works well. By the page's own count 95 of 100 seconds took at most 259 ms, the slowest 357 ms, and the sound had one gap. All four calls were right (the time, a timer of
  20 s and one of five minutes, a note), and it stopped when it was interrupted by voice.
  Two things went wrong in it, both in the page, and both are put right:
  - **A gap in the sound.** With tools one answer often follows right behind another ("Setting a timer", "The timer is set"). It was played at the end of the one before, whose last piece is shorter than a second, and so it began with what was left in hand there: 61, 88 and 107 ms instead of 200 in two
    replayed talks. A slower second then makes a gap ([the page's player with a clock of its own](raw/player.js) shows one before, none now). `tools/duplex_bench.py` had taken a player that begins every answer with 0.2 s in hand, so it could not see that; now it has one loudspeaker, too. That can only
    give more time than it counted with before, so the ten minutes above stay without gaps.
  - **A timer that was over, and no word of it.** The model speaks up about one even in the middle of a question (24 of 24 tries), but not always if the user has corrected it meanwhile ("make it five minutes instead": 4 of 8, [script](raw/timer-corrected.py)): it thinks the old one gone, and the page had
    no way to stop it. With the tool `stop_timer` it stopped the old one in 7 of 7 tries, and never when the user wanted a second one ([script](raw/timer-stopped.py)). Whoever gives it something that goes on by itself should give it a way to stop that, too.
- **The same person once more**, with both put right: 32 s, 95 of 100 seconds within 282 ms, the slowest 381 ms, no gap. A timer of 20 s was set and nothing corrected. "Your twenty-second timer is up" stands on the page before the line that says the timer is over: the model said so before it was told, and, as the person remembers, about
  20 s after the start. So it seems to have counted the seconds itself, which pass for it one by one, and when the event came it did not say it again. That is one case; how well it keeps time was not measured.

## Not as the authors do it, and not tried

- Their server answers a call that cannot be read with a message in Chinese; here it is in English.
- They let the silent part have its steps whatever the time. Here it is cut when the second is nearly over, but not below four steps: with one token a second the model lost the thread ("get get get").
- Speech is drawn as without tools (temperature 0.7); their default with tools is the likeliest token. `"decode_mode": "greedy"` does that. Thoughts and calls are always the likeliest token.
- What the model makes of tools is its own affair: it may say that it looks something up and not do it, or the other way round. In these runs that did not happen, but they are few and simple.
- Not tried: more than three tools at once, tools that take minutes, other cards, other languages.

## Once more

[fcref.sh](raw/fcref.sh) with [fcclient.py](raw/fcclient.py) runs the reference ([patch](raw/llama.cpp-omni.patch)), [fcour.sh](raw/fcour.sh) Pyroclast, [fccompare.py](raw/fccompare.py) compares them.
