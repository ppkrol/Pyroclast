# DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S on a 7900 XTX

The [five main shards](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5) total 96.71 GiB. Of 40 layers, 24 use Q1_0 for both gate and up. Down is Q1_0 in four of them, IQ1_S in 19 and IQ2_XXS in one. The 103 GiB IQ4_NL Engram table stayed on the SSD.

One Linux PC with a Radeon RX 7900 XTX (gfx1100, 24 GiB, 283 W cap), Ryzen 7 5700X, 96 GiB DDR4-3200 and a Samsung 980 PRO. Ubuntu 26.04, Rust 1.99.1, HIP 7.1, Clang and LLD 21.1.8. Release build based on Pyroclast 0.7.2 (`2f57555`).

## Reproduce the run

Set `dir` to the directory containing the shards and the three companion files. See [the model guide](../../MODELS.md) for the download. These settings left room for a 40,960-token context on this card, 2,334 experts in VRAM and 3,299 experts only on the SSD.

```sh
pyroclast serve --bind 127.0.0.1 --port 18083,18082 \
  --model "$dir/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf" \
  --ple "$dir/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --draft "$dir/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf" \
  --eyes "$dir/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" \
  --simd avx2 --threads 8 --reserve 2 --ram 66 --ssd auto --park 1 \
  --ctx 65536 --chunk 2048 --slots 1 --learn off
```

With the server warm, one client ran the standard benchmark over loopback.

```sh
python3 tools/bench.py --base http://127.0.0.1:18083 --rounds 1 --pause-seconds 2 \
  --gpu 'AMD Radeon RX 7900 XTX (gfx1100, 24 GiB, 283 W)' \
  --cpu 'AMD Ryzen 7 5700X (8 workers, AVX2)' --ram-gib 96
```

## Results

| Fresh prompt tokens | Read tok/s | Decode tok/s | First token (s) | First visible text (s) |
| ---: | ---: | ---: | ---: | ---: |
| 58 | 32.1 | 17.9 | 1.86 | 15.78 |
| 4,110 | 646.0 | 16.7 | 6.45 | None before the cap |
| 16,374 | 910.2 | 17.2 | 18.08 | 36.65 |

Each row is one sample with greedy generation, low reasoning effort and zero cached tokens. All three reached 512 output tokens. The 4K run spent its entire budget on reasoning. With reasoning off, all 12 sanity checks passed across instructions, retrieval and tool calls.

The rates include pauses from a local temperature monitor that suspended the server briefly when the GPU junction reached 73 °C with the fans running or 68 °C with them stopped. It kept the 90 °C emergency cutoff. These controls are local to the test PC. The two seconds of idle time between requests are excluded.

[Per-request timings and evaluations](results.json) include the prompt and decode counts, time to first token, time to first answer text, and SHA-256 digests of the model files.
