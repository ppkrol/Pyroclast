# MiniCPM-o 5.5: pictures

The picture reader (`vision/MiniCPM-o-5_5-vision-F16.gguf`), how a picture is cut up, and where its tokens stand. Hearing came after this page: [2026-12-31-minicpm-o-sound](../2026-12-31-minicpm-o-sound). The language model alone:
[2026-12-31-minicpm-o-text](../2026-12-31-minicpm-o-text).

**Machine:** Radeon RX 7900 XTX (24 GB, driver 32.0.32029.2010), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried.

## Speed

The reader alone: 63 ms for a picture of 448 x 448 (64 tokens), 151 ms for one of 1024 x 620, which is read once as a whole and in 2 x 2 tiles (300 tokens). Timed once each, after a first run.

## Is it right?

**Cutting up and positions.** 15 shapes from 64 x 64 to 5000 x 400: overview, tiles, number of tokens and all three positions of every token are what the authors' own code gives
([positions.py](raw/positions.py)); this is a unit test (`src/minicpm/canvas.rs`).

**The reader**, against the authors' code written out in PyTorch, FP32 on the processor, with the weights of the same file ([reader.py](raw/reader.py), [compare-reader.py](raw/compare-reader.py)).
The picture itself is prepared by Pillow there and by Pyroclast here; at most 0.0045% of the numbers are more than half a colour step apart, none more than one step.

| Picture | Read as | Tokens | Cosine of the worst token |
| --- | --- | ---: | ---: |
| 448 x 448 | one | 64 | 0.9999998 |
| 720 x 420 | whole and 2 x 1 tiles | 186 | 0.9999999 |
| 600 x 390 | whole and 2 x 1 tiles | 186 | 0.999999 |
| 1024 x 620 | whole and 2 x 2 tiles | 300 | 0.999992 |

**Scores of the answer** after a picture against llama.cpp 9bee005 on the processor (Q4_K_M, [mtmdlogits.cpp](raw/mtmdlogits.cpp), the reader's file renamed for it by [mmproj.py](raw/mmproj.py),
[kl-pictures.py](raw/kl-pictures.py)); mean KL divergence, and how often both find the same token most likely:

| Picture | Tokens of the prompt, both | Writing | Reading |
| --- | ---: | ---: | ---: |
| 1024 x 620 | 345 | 0.0013, 63 of 64 | 0.0018 |
| 600 x 390 | 226 | 0.0058, 56 of 57 | 0.0054 |

That is no more than the two differ in plain text (0.0086). One difference is known: llama.cpp gives the mark `<image>` the row and column of the picture's first token, the authors' code one less, and Pyroclast does what the authors do.

- **`chat --verify` with a picture**, writing and reading the same prompt:
  Q4_K_M and Q8_0, 1024 x 620: the same best token 13 of 13 times, 2 to 6 tokens per pass identical to the last bit.
- **`tools/server_test.py`** with Q4_K_M and the reader: [all 52 checks](raw/server-test-Q4_K_M.txt), among them two pictures in a message, a picture from a tool, going on about a picture without reading it again
  (24 of 232 tokens), another picture of the same size, and damaged ones.
- **Text as before**, Q4_K_M: `check` at 60, 2040 and 5000 (12 of 12, identical to the last bit), `same` at 5000 (200 tokens, temperatures 0, 0.7 and 1: identical).
- **`cargo test --release`** with all kernels for gfx1100: 356 passed.
- **Other models:** only `kernels/minicpm.cpp` changed among the kernels, so theirs are the same as before.

Not tried: RDNA 2 and RDNA 4 (the kernels compile for gfx1030 and gfx1200 and need no memory for registers), and video.
