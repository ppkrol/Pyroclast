# MiniCPM-o 5.5: live conversations

It listens and speaks at the same time (full duplex), without tools: `/v1/realtime` over a WebSocket, `pyroclast duplex`, and a page with a microphone (`tools/duplex_live.py`). [How to use it](../../USAGE.md#live-conversations).

**Machine:** Radeon RX 7900 XTX (24 GB, driver 32.0.32029.2010), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried. `serve --voice on`, everything else as it is by default. All tests are in English but one recording.

## Is it fast enough?

A second of the conversation has to be done within a second: hearing it, looking at a picture, deciding, up to 18 words, and a second of speech. [`tools/duplex_bench.py`](../../../tools/duplex_bench.py) played a recording of 41 s with three questions again and again for ten
minutes, as fast as it is spoken ([script](raw/long.sh)):

| Ten minutes, 600 seconds each | Within a second | Half of them | 95 of 100 | The slowest | First sound of an answer (half of them, the latest) | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4_K_M, sound](raw/ten-minutes-Q4_K_M.txt) | 600 | 86 ms | 223 ms | 257 ms | 194 ms, 258 ms | 0 |
| [Q4_K_M, a picture every second](raw/ten-minutes-pictures-Q4_K_M.txt) | 600 | 177 ms | 344 ms | 377 ms | 330 ms, 355 ms | 0 |
| [Q8_0, sound](raw/ten-minutes-Q8_0.txt) | 600 | 91 ms | 297 ms | 452 ms | 265 ms, 377 ms | 0 |
| [Q8_0, a picture every second](raw/ten-minutes-pictures-Q8_0.txt) | 600 | 300 ms | 488 ms | 600 ms | 448 ms, 541 ms | 0 |

The first line was measured a few commits before the others; what changed in between (interruptions, and how pictures are read) does not concern it.

- **Gaps:** a player that keeps 0.2 s in hand would never have run out of sound within an answer.
- **First sound:** counted from the end of the second after which the model decided to speak. Whoever talks to it waits longer: decisions come once a second, and the first second of speech begins with silence (up to 0.9 s of it when it starts with a word or two), so that the
  next one arrives in time. That is how the authors do it.
- **The words come before the voice.** In three answers that begin with two or three words the voice began 1.15 to 1.29 s after them (Q4_K_M), and later on a word is heard one to two seconds after the second it was written in began, by the model's own ears
  ([script](raw/words-and-voice.py)). The server sends both as soon as they are there; the page in `tools/duplex_live.py` keeps the words back until about the time they are heard.
- **Where the time goes** with Q4_K_M: hearing 29 to 35 ms, reading 26 ms, up to 50 ms for the words, 105 ms for a second of speech. A picture (1280 x 720, seen as a whole in 64 tokens) takes 60 ms, and 35 ms more to read.
- With pictures the second is read as a prompt. In passes of six tokens, the way a second of sound is read, Q8_0 needed 490 to 724 ms for that alone and 95 of 100 seconds took up to 1042 ms; as a prompt it is about 160 ms.
- **Memory:** a conversation on the server holds 1.03 GiB of VRAM for as long as it lasts: 0.32 GiB for its context of 16,384 tokens, the rest for ears and eyes, with room for a frame of any shape. Without pictures it is 0.66 GiB (measured with `duplex`, Q4_K_M).
  Experts give way for that. The program prints the number.

## Is it right?

**Decisions and words** against [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) (commit 47bc188, on the processor, FP32 where it can, the same Q4_K_M file; [patch](raw/llama.cpp-omni.patch) to build it on Windows and to use the settings of the authors' Python code, which
decides otherwise than that program by default). It took the likeliest token everywhere; Pyroclast was made to say the same words (`--follow`), so that both had the same chat at every step ([all numbers](raw/against-reference.txt)):

| Recording | Seconds | The same decision, listen or speak | The same likeliest token | Mean KL over the 8 best |
| --- | ---: | ---: | ---: | ---: |
| A question in Chinese | 21 | 21 | 80 of 83 | 0.0070 |
| Three questions | 41 | 41 | 136 of 138 | 0.0177 |
| A story, interrupted by the user | 33 | 33 | 87 of 91 | 0.0052 |
| Counting to twenty | 24 | 24 | 86 of 86 | 0.0029 |
| Film and sound, a picture every second | 31 | 30 | 93 of 96 | 0.0085 |

The one other decision is a close call: the chance of speaking was 0.58 there and 0.29 here, and the line is at 0.3 (read in passes of six tokens: 0.35). Pyroclast then speaks up at the next such moment instead. llama.cpp rounds its inputs to 8 bits, and two runs of Pyroclast
differ a little, too, because the processor and the card round differently. The ears of both differ by 0.5 to 1.8% from second to second (first recording, [script](raw/ears.py)).

**Can one understand it?** The model's own ears wrote down what it had said in five answers: 96.3% of 220 words the same with [Q4_K_M](raw/heard-Q4_K_M.txt), all of 218 with [Q8_0](raw/heard-Q8_0.txt). One of the five is a story of 45 s.

**Interrupting it.** By voice ("Stop, please. Wait. I have another question...") the model ends its answer itself, within one or two seconds, and answers the new question; the reference does the same ([here](raw/duplex-barge-en-Q4_K_M.txt), [there](raw/reference-barge-en.txt)).
`response.cancel` silences it at once. In the chat such an answer ends as if the model had ended it; without that, it went on with its story a second later in three of three tries. With it, one of three still went on after a second or two, because nobody had said anything.

**It speaks up by itself.** Asked to say how many spectators there are "whenever the camera view flips to show the audience", it waited and did so when the view changed ([here](raw/duplex-spectators-Q4_K_M.txt), [there](raw/reference-spectators-seen.txt)). It said seven both times, and so did the reference; nobody counted them.

**When the context is full** the oldest seconds are forgotten: their keys and values go, the state of the linear attention stays. That is what the authors' C++ does. The other way would be to read the last seconds again. Both against a conversation that forgot nothing,
on 60 seconds after 576 of 2,000 tokens had gone ([numbers](raw/forgetting.txt), [script](raw/two.py)):

| | The same decisions | Greatest difference of the chance to speak | Mean KL over the 8 best |
| --- | ---: | ---: | ---: |
| Forgotten, the state stays (what Pyroclast does) | 60 of 60 | 0.0007 | 0.0032 |
| The last seconds read again | 60 of 60 | 0.0231 | 0.0073 |

Nothing has to be read again, and with `PYROCLAST_SUMS=1` every key and value that stays was compared before and after: identical. In the ten minutes with pictures the context was full nine times, without a second that stood out.

**Checks** on this version:

- **`tools/server_test.py`** with eyes, ears, voice and two recordings: [all 78 checks](raw/server-test-Q4_K_M.txt) with Q4_K_M, eleven of them about live conversations. With Q8_0 [77 of 78](raw/server-test-Q8_0.txt), all eleven among them. The one that fails has nothing to do with live
  conversations: asked for the first three words of its answer about a recording, the model said "The longitudinal axis". That is the model: over twelve such chats it was wrong twice when the chat went on, and four times when the same chat was read as a whole, with the same words
  ([all of them](raw/asked-on-Q8_0.txt), [script](raw/asked-on.py)). The whole test had not been run with Q8_0 before.
- **`check`** with [Q4_K_M](raw/check-Q4_K_M.txt) at 60, 2040 and 5000 and with [Q8_0](raw/check-Q8_0.txt) at 60 and 2040: 12 of 12, identical to the last bit.
- **`same --at 5000`** with the voice loaded, temperatures 0, 0.7 and 1: identical ([Q4_K_M](raw/same-Q4_K_M.txt) 200 tokens, [Q8_0](raw/same-Q8_0.txt) 150). Its speeds mean nothing: a compiler was running.
- **`cargo test --release`** with all kernels for gfx1100: 389 passed.
- **Other models:** no file in `kernels/` was changed.
- **A person with a microphone** talked to it for 101 s through `tools/duplex_live.py` (Q4_K_M) and found that it works well. Nothing was measured there.

## Not as the authors do it, and not tried

- The voice is the one that comes with the files. `voice.ref_audio` is only heard by the language model.
- Their Python code takes ten steps of the diffusion, the prepared voice works with five.
- Frames are seen as a whole; the authors can cut some of them up for more detail.
- Whether programs made for the authors' own service (`minicpmo-serve`) work with this endpoint was not tried. The messages were taken from the source of llama.cpp-omni.
- Tools, several conversations at once, other cards, and languages other than English (but for one question in Chinese).

## Once more

[cases.py](raw/cases.py) cuts the recordings (the model's own samples, and sentences spoken by a voice of Windows), [ref.sh](raw/ref.sh) runs the reference, [our.sh](raw/our.sh) Pyroclast, [compare.py](raw/compare.py) compares them, [live_heard.py](raw/live_heard.py) lets it listen to itself.
