# MiniCPM-o 5.5 on the page

The page in the browser (`pyroclast ui`) finds, downloads and starts MiniCPM-o, and talks with it live. [How to use it](../../USAGE.md#talk-with-minicpm-o). Without the page: [live conversations](../2026-12-31-minicpm-o-duplex/README.md), [with tools](../2027-01-01-minicpm-o-duplex-tools/README.md).

**Machine:** Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11, ROCm 10.2. No other card was tried. The model was started by the page with **Voice** on and everything else automatic.

<img src="camera.png" width="760" alt="The Chat page during a live conversation: what the model said, a picture from the camera with a blue square, and the buttons for microphone, camera, screen, interrupting and ending">

## Does the sound hold?

The page in Chrome, without a window, a recording in place of the microphone ([uilib.py](raw/uilib.py), [ui_talk.py](raw/ui_talk.py)). Nothing in the program knows of the test. The numbers are those the page shows below a conversation: how long the engine took for each second of it, and how often the loudspeaker had nothing to play although
an answer was not over.

| | Seconds | 95 of 100 within | The slowest | Gaps |
| --- | ---: | ---: | ---: | ---: |
| [Q4_K_M, a camera, six tools, the same 66 s again and again](raw/five-minutes-Q4_K_M.txt) | 300 | 455 ms | 483 ms | 0 |
| [Q8_0, a camera, four tools](raw/one-minute-Q8_0.txt) | 62 | 728 ms | 778 ms | 0 |
| Q4_K_M, a search on the internet | 30 | 260 ms | 349 ms | 0 |
| Q4_K_M, the screen | 22 | 432 ms | 491 ms | 0 |
| Q4_K_M in Firefox 162, a camera | 21 | 353 ms | 442 ms | 0 |
| Q4_K_M in Firefox 162, a camera, another tab in front | 14 | 338 ms | 338 ms | 0 |

Six tools are the clock, two for timers, notes, and the two for the internet. In all five minutes each call was the right one: the time, a timer of 20 seconds, its end and one of five minutes instead, a note.

## What was tried

- **Camera:** a red circle, then a blue square. Asked twice, it named both. While another tab is in front, as when you show it a window, the pictures go on: 15 of 16 were sent then, all different.
- **Interrupting** with the space bar in the middle of a story: silence at once, and the page keeps what was said up to there.
- **What can go wrong** ([ui_hard.py](raw/ui_hard.py)): no permission for the microphone, no microphone, a second tab that wants to talk or to chat, the model stopped in the middle, the page left and opened again, the chat deleted or another one opened meanwhile. The page says what is wrong each time, and the next conversation begins.
- **The ordinary chat** ([ui_chat.py](raw/ui_chat.py)): thinking on and off, a spoken answer, stopped and heard again, a recording from the microphone, written down word for word, and one from a file.
- **The download** ([hub.py](raw/hub.py)), from a server on this PC that plays Hugging Face with the real files: with the model there and the rest missing, the nine others came, each into its folder, and the model was found with eyes, ears and voice. Nothing was downloaded from Hugging Face itself.
- **Other models** ([ui_other.py](raw/ui_other.py)): with Muse Glimmer and Qwen4 nothing of this shows, and what the page sends is what it sent before.
- **A person with a microphone** talked to it on the page for 69 s (Q4_K_M) and found that it works. What was tried in it, and its times, were not written down.
- **Who may talk:** the page's rules for the browser allow one address more, the page's own as a WebSocket. Other pages are refused, and so is a program that does not say where it comes from (unit tests).

One old fault came to light: starting a model again while it runs failed now and then ("The running model could not be stopped"), because the page tried to end it twice. Now 20 of 20 starts worked ([ui_again.py](raw/ui_again.py)).

## Everything else on this version

- **`tools/server_test.py`** with eyes, ears, voice and two recordings, Q4_K_M: [all 85 checks](raw/server-test-Q4_K_M.txt).
- **`check`** at 60, 2040 and 5000: [12 of 12, identical to the last bit](raw/check-Q4_K_M.txt). **`same --at 5000`**, temperatures 0, 0.7 and 1, 200 tokens: [identical](raw/same-Q4_K_M.txt). Both with the voice loaded.
- **`cargo test --release`** with all kernels: 403 passed.
- No kernel, and nothing in the engine or the server, was changed for the page.

## Not tried

- A conversation in Chrome or Firefox on Linux, or in Safari.
- Another device: the page opens on this PC only.
- More than five minutes at a stretch on the page. Without it, ten minutes were measured.
