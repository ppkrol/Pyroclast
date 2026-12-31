# MiniCPM-o 5.5: speaking

Answers that are spoken while they are written (`--voice on`), `pyroclast say` and `chat --speak`. The user speaks or writes, then the model answers: both at once (full duplex) is not supported yet.
Files: `tts/MiniCPM-o-5_5-tts-F16.gguf` and the five in `token2wav-gguf/`. The voice is the one in `prompt_cache.gguf`; there is no other, and cloning one is not supported.

**Machine:** Radeon RX 7900 XTX (24 GB, driver 32.0.32029.2010), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried.

## Speed

[`pyroclast voice-test`](raw/voice-test.txt) without the language model, on 171 sound tokens of an English sentence; medians, and what 95 of 100 stay within:

| Part | VRAM | Time for a second of speech |
| --- | ---: | ---: |
| Words to sound tokens (Llama, 20 layers, f16) | 0.61 GiB, 0.23 of it its memory | 83 ms (25 tokens of 3.34 ms; 3.84) |
| Sound tokens to spectrogram (conformer, diffusion in 5 steps) | 0.78 GiB, 0.29 of it its memory | 29.8 ms (30.4) |
| Spectrogram to sound (vocoder) | 0.13 GiB | 7.2 ms (7.5) |
| All | 1.52 GiB | 120 ms |

In the server the first sound came 157 to 169 ms after the first word was written (Q4_K_M; Q8_0, with half of its experts in RAM: 213 to 225 ms), and prompts of 20 to 30 tokens took 50 to 80 ms before that. The language model waits while the voice calculates.

What it costs those who do not speak: `bench --ctx 65536 --pp 16384 --tg 256 --rounds 3 --text docs/HOW-IT-WORKS.md`, Q4_K_M, third round ([before](raw/bench-Q4_K_M-old.txt), [now](raw/bench-Q4_K_M-new.txt), [with the voice](raw/bench-Q4_K_M-voice-on.txt)).
This text is guessed ahead, so the speeds of writing are high.

| | Experts in VRAM at the start | Reading | Writing |
| --- | ---: | ---: | ---: |
| Before (3cbb07f) | 9,969 of 10,240 | 7,606 tok/s | 604 tok/s |
| Now, `--voice off` (default) | 9,969 | 7,573 tok/s | 605 tok/s |
| `--voice on`, nothing spoken | 9,132 | 7,456 tok/s | 603 tok/s |

## Is it right?

Each network against the authors' calculation written out in PyTorch, FP64 on the processor, with the weights of the same files ([t2w.py](raw/t2w.py), [tts.py](raw/tts.py)). The noise that the diffusion and the vocoder begin with came from files. That PyTorch
code was checked against [llama.cpp-omni](raw/t2wref.cpp) first (FP32 on the processor): their spectrograms differ by 87 to 94 dB, mostly because ggml takes GELU from a table.

| Network | Input | Difference |
| --- | --- | --- |
| Words to sound tokens | the sentence's hidden states, 174 rows of scores | mean KL 4.6e-8, worst 3.0e-7; the same best token 174 of 174 times |
| | random numbers as hidden states, 697 rows | mean KL 4.3e-8, worst 5.1e-7; 697 of 697 |
| Conformer | windows of 1 to 28 tokens, up to 11 in a row | relative error 4.3e-7 to 5.3e-7, worst frame 1.1e-6 |
| Diffusion, after 5 steps | the same | relative error 3.3e-7 to 3.9e-7, worst frame 8.9e-7 |
| Vocoder alone, on the reference's spectrogram | 0.04 to 10.1 s | 72 to 106 dB, whichever way the frames are divided |
| All the way from sound tokens to sound | 0.04 to 10.1 s | 49 to 99 dB; the longer, the less |

**Why long sound differs more:** the phase of the voice adds up its pitch. A spectrogram that is 88 dB away gives a pitch up to 0.34 Hz off, and after ten seconds the two waves are 12.7 dB apart although they sound the same. That is how far the two
references are from each other; on the same spectrogram they are 55 dB apart ([phase.py](raw/phase.py)). Pyroclast calculates pitch and phase in FP64, as the authors do.

**What the language model hands over** is the input of its output matrix, so `check` covers it. Against llama.cpp on the processor, at the 22 words of that sentence: cosine 0.995 (median), 0.991 (worst). llama.cpp rounds its inputs to 8 bits, and two runs of
Pyroclast differ by up to 7% themselves, because an expert that the processor calculates rounds differently from one on the card. So the same request need not give the same sound twice.

**Does one understand it?** The model's own ears wrote down what it had said (temperature 0), and the words were compared with the text:

| Six spoken answers in English ([heard.py](raw/heard.py)) | Words | Speech | Alike | Voice, per second of speech | First sound |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q4_K_M](raw/heard-Q4_K_M.txt) | 438 | 164 s | 97.0% | 107 ms | after 157 to 169 ms |
| [Q8_0](raw/heard-Q8_0.txt) | 433 | 170 s | 97.6% | 109 ms | after 213 to 225 ms |

What differs is mostly not the voice: "midair" for "mid-air", and the numbers of a list in Markdown, which it does not say. Whoever wants only speech should ask for plain sentences. `say` with [444 words](raw/long.txt) (142 s, Q4_K_M) came back 97.8% alike,
with British spelling counted as errors, and 227 s in one go worked, too.

- **Languages:** English is what was tested. Two answers in Chinese came back without an error, nobody has listened to them. Polish is babble (two answers, 0 and 4% alike).
- **`tools/server_test.py`**: with Q4_K_M, eyes, ears, voice and two recordings [all 67 checks](raw/server-test-Q4_K_M.txt), nine of them about speech; with Q8_0 [those nine](raw/server-test-speech-Q8_0.txt).
- **Text as before:** `check` with Q4_K_M at 60, 2040 and 5000 and with Q8_0 at 60 and 2040: 12 of 12, identical to the last bit. `same` at 5000 with the voice loaded, temperatures 0, 0.7 and 1: identical (Q4_K_M 200 tokens, Q8_0 150).
- **Other models:** among the kernels only `kernels/voice.cpp` is new. The disassembly of `qwen4a`, `minicpm` and `probe` for gfx1100 is the same as before.
- **`cargo test --release`** with all kernels for gfx1100: 373 passed.

Not as the authors do it: the first piece of a stream has no 0.16 s of silence before it, and a voice that has used up its 4,096 places (about 130 s of speech) goes on without a memory of what it said. The prepared voice only works with five steps of the
diffusion; the authors' own code takes ten.

Not tried: RDNA 2 and RDNA 4 (the kernels compile for gfx1030 and gfx1200 and need no memory for registers).

## Once more

```
pyroclast say TEXT --keep DIR/words         # words and hidden states
python raw/tts.py DIR/words                 # what the reference says to them, and its scores
python raw/cases.py DIR                     # windows of sound tokens and noise
python raw/t2w.py DIR/long                  # spectrogram, pitch and sound of the reference
pyroclast voice-test DIR/words DIR/long --model FOLDER
```
