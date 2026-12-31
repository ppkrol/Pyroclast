# MiniCPM-o 5.5: hearing

The ears (`audio/MiniCPM-o-5_5-audio-F16.gguf`): recordings in a chat, and a recording heard live, second by second. Speaking is not supported yet, and the live way is not
connected to the language model yet: so far only `pyroclast hear --live on` uses it.

**Machine:** Radeon RX 7900 XTX (24 GB, driver 32.0.32029.2010), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried.

A second of sound becomes ten tokens. In a request it is a part `{"type": "input_audio", "input_audio": {"data": BASE64, "format": "wav"}}` of a user message or a tool's result, or an `audio_url` with a
`data:` URL. WAV, MP3, M4A, AAC, FLAC and WebM, any rate and number of channels, up to an hour; Ogg too if ffmpeg is installed. What a file is, its first bytes say, not `format`.

## Formats other than WAV

Windows' own decoders open them (Media Foundation), and ffmpeg if those fail; on Linux ffmpeg alone (not tried there). Either works in a process of its own with a time limit. One second out of the middle of the same speech, against ffmpeg 9.0.2
(`opens_like_ffmpeg` in `src/minicpm/decode.rs`):

| File | Difference |
| --- | ---: |
| FLAC | none |
| WebM (Opus) | -137.6 dB |
| MP3, 128 kbit/s, 48 kHz | -72.5 dB |
| MP3, variable, stereo, 44.1 kHz | -69.9 dB |
| MP3, 32 kbit/s, 22 kHz, without any header | -72.6 dB |
| M4A and AAC | -67.1 dB |

The decoders hand out up to 36 ms more or less of the silence at the beginning. Of 360 damaged files, two M4A files kept Media Foundation busy without end: hence the process of its own. ffmpeg then opened the one that was tried, after 10 s.

## Speed

`pyroclast hear FILE`, the ears alone; their weights stay in RAM and travel to the card each time.

| Recording | Whole | Live |
| --- | ---: | ---: |
| 6.0 s | 28 ms | 36 ms for a second (five seconds) |
| 30.3 s | 82 ms | 29 ms for a second (half of them), 35 at most |

They need 0.08 to 0.13 GiB of VRAM while they listen, and 0.29 GiB more for as long as a live recording goes on. A chat with 9 minutes and 8 seconds of sound (5,512 tokens) began to answer after 2.4 s, loading the ears included.

## Is it right?

**The ears** against the authors' code: their own classes prepare the sound, their encoder is written out in PyTorch, FP32 on the processor, with the weights of the same file
([hear.py](raw/hear.py), [compare-ears.py](raw/compare-ears.py)). The live way includes their sliding window, and that they forget what was heard after 29 s, when the places are used up.

| Recording | Tokens | Cosine of the worst token | Relative error, half of the tokens | Worst |
| --- | ---: | ---: | ---: | ---: |
| 6.0 s, whole | 60 | 0.9999999 | 1.3e-5 | 5.2e-5 |
| 6.0 s, live | 50 | 0.9999998 | 1.2e-5 | 7.6e-5 |
| 30.3 s, whole | 303 | 0.9999998 | 2.2e-5 | 3.9e-4 |
| 30.3 s, live | 300 | 0.9999998 | 1.9e-5 | 2.5e-4 |
| 73.1 s, whole | 731 | 0.9999998 | 1.7e-5 | 1.1e-4 |
| 73.1 s, live | 730 | 0.9999998 | 1.7e-5 | 1.2e-4 |

The numbers of the frames differ by 2.1e-5 at most.

**Scores of the answer** (a transcript) after a recording against llama.cpp 9bee005 on the processor, which got the tokens of the PyTorch ears ([embdlogits.cpp](raw/embdlogits.cpp), [kl-sound.py](raw/kl-sound.py)); mean KL divergence, and how often
both find the same token most likely:

| | Writing | Reading |
| --- | ---: | ---: |
| Chinese, 6.0 s, Q4_K_M | 0.0009, 22 of 22 | 0.0012, 22 of 22 |
| English, 30.3 s, Q4_K_M | 0.0424, 19 of 20 | 0.0094, 19 of 20 |
| English, 30.3 s, Q8_0 | 0.0038, 20 of 20 | 0.0176, 20 of 20 |

The first token of the English answer with Q4_K_M makes nearly all of the difference: whether the transcript begins with "Tell" is a close call there. llama.cpp gives it 0.22, Pyroclast 0.38 (reading) and 0.75 (writing), Q8_0 0.93, and
llama.cpp with [the patch that stops its rounding](../2026-12-22-qwen4-3bit/llama-exact.patch) 0.48. On the tokens of the recording itself, whose predictions nobody uses, the scores are far more sensitive: there and in the prompt
llama.cpp is 0.350 away from its patched self and Pyroclast 0.378 ([kl-exact.py](raw/kl-exact.py), 326 tokens).

- **What it understands**, Q4_K_M, temperature 0: transcripts of an English sentence (as the sample's own description has it), of Chinese speech and of another English recording in 48 kHz. Asked for the English sentence near the end of nine minutes of
  Chinese speech, it wrote that sentence.
- **`tools/server_test.py`** with Q4_K_M, eyes and ears and `--speech` twice: [all 58 checks](raw/server-test-Q4_K_M.txt), among them going on about a recording without hearing it again (21 of 887 tokens), two recordings and a picture with a recording in one message,
  and damaged ones.
- **Text as before**, Q4_K_M: `check` at 60, 2040 and 5000 (12 of 12, identical to the last bit), `same` at 5000 (200 tokens, temperatures 0, 0.7 and 1: identical).
- **`chat --verify`** with the 30.3 s recording, Q4_K_M and Q8_0: writing and reading find the same best token 13 of 13 times, 2 to 6 tokens per pass identical to the last bit.
- **`cargo test --release`** with all kernels for gfx1100: 366 passed.
- **Other models:** only `kernels/minicpm.cpp` changed among the kernels, so theirs are the same as before.

- **MP3 and M4A** instead of the two WAV files: [the same 58 checks](raw/server-test-Q4_K_M-mp3-m4a.txt).

**Empty answers, corrected after the first version of this page:** asked to think about two recordings, the model ended its thoughts with `<|tts_eos|>` in 13 of 40 answers (temperature 0.6), and there was no answer; with the same words as text in none of 40.
That mark is now forbidden while it thinks: 0 of 40.

**A fault found on the way:** `pyroclast logits --mode decode` with `--from` before the end of a recording (or a picture) handed stand-ins to the card as if they were words. The kernel read far behind the table, and Windows reset
the driver once (LiveKernelEvent 141). Chats and the server never do this. The engine now refuses before it touches the card, and `logits` and `check` say why.

Not as the authors do it: recordings in one message are heard one by one, not joined first, and an answer in writing does not begin with `<|tts_bos|>`.

Not tried: RDNA 2 and RDNA 4 (the kernels compile for gfx1030 and gfx1200 and need no memory for registers).
