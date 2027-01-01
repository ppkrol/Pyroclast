# MiniCPM-o 5.5 with 16 and 20 GB, and the 3-bit file

`MiniCPM-o-5_5-mix_q3gud_im.gguf` (14.4 GiB, the experts in Q3_K) from [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf), downloaded with the page, checksum compared; and how this file and Q4_K_M do with less graphics memory.

**Machine:** Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. **No smaller card was tried:** `--card 16` and `--card 20` let Pyroclast use no more memory than such a card has. A real one also calculates more slowly, so these numbers say that the memory is enough, not how fast
such a card is.

## With less graphics memory

`serve --voice on`, everything else automatic ([script](raw/q3b.sh)). Chats: three, one after another, 200 to 600 tokens each. Live conversation: 75 s, a picture every second, with tools.

| | Experts in VRAM | Writes | Live: 95 of 100 seconds within | The slowest | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 GB, [3-bit](raw/card16-mix_q3gud_im.txt) | 5,742 of 10,240 | 191 to 225 tok/s | 472 ms | 630 ms | 0 |
| 16 GB, [Q4_K_M](raw/card16-Q4_K_M.txt) | 5,353 | 162 to 210 tok/s | 549 ms | 637 ms | 0 |
| 20 GB, [3-bit](raw/card20-mix_q3gud_im.txt) | 7,514 | 213 to 236 tok/s | 513 ms | 531 ms | 0 |
| 20 GB, [Q4_K_M](raw/card20-Q4_K_M.txt) | 7,005 | 201 to 230 tok/s | 526 ms | 549 ms | 0 |
| 24 GB, [3-bit](raw/card24-mix_q3gud_im.txt) | 9,793 | 243 to 247 tok/s | 451 ms | 463 ms | 0 |

Both files had a context of 262,144 tokens everywhere. What the model says differs from run to run, and a second with more words takes longer: differences of a few per cent mean nothing.

**The smaller file gains little.** It is 27% smaller on the drive, but only 7% more of its experts fit on the card: the kernels that take any format keep 3 bits in places for 4. So Q4_K_M is the better choice with 16 GB, too, unless the drive is short of room.

## What it costs

Scores of the last 64 tokens of two texts (1,217 tokens of `docs/HOW-IT-WORKS.md`, 1,500 of `src/server.rs`), writing:

| | Prose | Code |
| --- | ---: | ---: |
| Q4_K_M against Q8_0, mean KL divergence | 0.041 | 0.007 |
| 3-bit against Q8_0 | 0.059 | 0.062 |

## Is it right?

- **Against llama.cpp** on the processor with the same file: mean KL 0.0085 and 0.0089 (prose, writing and reading), 0.0030 and 0.0033 (code), the same likeliest token 62, 61, 63 and 63 of 64 times ([numbers](raw/against-llama.cpp.txt)). That is as near as [with Q4_K_M](../2026-12-31-minicpm-o-text/README.md#is-it-right) in prose; in code Q4_K_M was nearer (0.00002).
- **`check`** at 60, 2040 and 5000: [12 of 12, identical to the last bit](raw/check.txt). **`same --at 5000`**, 150 tokens, temperatures 0, 0.7 and 1: [identical](raw/same.txt).
- **`tools/server_test.py`:** all 85 checks [the second time](raw/server-test-again.txt). [The first time](raw/server-test.txt) two about tools in a live conversation failed: asked for the weather in Oslo again, late in a long conversation, it did not call the tool, twice in a row. In three more runs of the live checks alone that did not happen.
  What it said instead was not recorded; the test now does that. With Q4_K_M it has not been seen.
- In eight conversations as fast as they are answered ([script](raw/q3oslo.py)) it called the weather tool both times it was asked for the same city, and so did Q4_K_M.

Not tried: less than 64 GB of RAM, less than 16 GB of graphics memory.
