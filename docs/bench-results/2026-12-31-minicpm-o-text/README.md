# MiniCPM-o 5.5: the language model

Text only; pictures came after this page: [2026-12-31-minicpm-o-pictures](../2026-12-31-minicpm-o-pictures). Hearing and speech are not supported yet. Files from [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf), checksums compared.

**Machine:** Radeon RX 7900 XTX (24 GB, driver 32.0.32029.2010), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried.

## Speed

`pyroclast bench --ctx 65536 --pp 16384 --tg 256 --rounds 2`, temperature 0, two rounds. The model has no draft model here: only text that repeats is guessed ahead, so the speed of writing depends much on the text.

| File | Experts in VRAM at the start | Reading 16,384 tokens | Writing 256 tokens |
| --- | ---: | ---: | ---: |
| Q4_K_M, 19.7 GiB | 9,969 of 10,240 | 7,230 and 7,531 tok/s | 372 and 250 tok/s |
| Q8_0, 34.4 GiB | 5,501 of 10,240 | 7,000 and 7,633 tok/s | 158 and 160 tok/s |

In chats of the server test, where little repeats, Q4_K_M writes about 245 tok/s.

## Is it right?

Scores of the last 64 tokens of two texts (1,217 tokens of `docs/HOW-IT-WORKS.md`, 1,500 of `src/server.rs`) against llama.cpp 9bee005 on the processor (`rawlogits`, [kl.py](raw/kl.py)); mean KL divergence, and how often both find the same token most likely:

| | Prose, writing | Prose, reading | Code, writing | Code, reading |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 0.0086, 62 of 64 | 0.0076, 63 of 64 | 0.00002, 64 of 64 | 0.00002, 64 of 64 |
| Q8_0 | 0.0048, 62 of 64 | 0.0047, 63 of 64 | 0.00001, 64 of 64 | 0.00001, 64 of 64 |

How much of that is noise: llama.cpp rounds the inputs of its products to 8 bits. With [the patch that stops this](../2026-12-22-qwen4-3bit/llama-exact.patch) (`EXACT="Q4_K,Q6_K,"`, prose, Q4_K_M) it is
0.0099 away from itself without the patch, and Pyroclast is 0.0074 away from the patched one. So Pyroclast is nearer to the full calculation than llama.cpp is. What 4 bits cost against 8 is 0.043.

- **`check`:** Q4_K_M at 1, 60, 1500, 2040, 3000, 4094, 5000, 8187 and 20000, Q8_0 at 60, 2040 and 8187: the same best token 12 of 12 times everywhere, 2 to 6 tokens per pass identical to the last bit.
- **`same`:** Q4_K_M at 900 and 5000 (200 tokens), Q8_0 at 5000 (150), temperatures 0, 0.7 and 1: identical.
- **`tools/server_test.py`** with Q4_K_M: [all 47 checks](raw/server-test-Q4_K_M.txt). It asks for thoughts where a check wants to see some, because this model only thinks if asked to.
- **Long prompts:** seven lines out of a list were asked for, at 13,806, 36,143 and 73,368 tokens: 7, 7 and 5 right. A build of llama.cpp for the same card misses the same two at 73,368 tokens, one of them with the same wrong number.
- **Other models:** the disassembly of `qwen4a`, `gemma` and `gemmax` for gfx1100 is the same as before; these are the kernels whose headers were touched.

Not tried: RDNA 2 and RDNA 4 (the kernels compile and need no memory for registers), `--slots`, `--kv` other than f16 (refused), `--kv-spill` (refused), experts on the SSD.
