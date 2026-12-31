# ocr-engine

An inference engine for DeepSeek-OCR, DeepSeek-OCR-2, Unlimited-OCR and Unlimited-OCR-2, on Apple Metal and NVIDIA
CUDA.

The output matches the Hugging Face reference token for token, and it does not depend on the batch size or the load.
The engine has its own converter, and it also reads the GGUF files that llama.cpp makes for these models (llama.cpp has
no support for Unlimited-OCR-2).

Work in progress.

## Requirements

- Apple silicon with Metal, or an NVIDIA GPU with compute capability 5.2 or newer and the CUDA toolkit. Below 7.5
  (Turing) it has to be CUDA 12, version 13 no longer builds for these cards. See [Older NVIDIA cards](#older-nvidia-cards)
- CMake 3.20 or newer and a C++17 compiler

## Build

```sh
cmake -B build
cmake --build build -j
```

## Models

You need two bf16 GGUF files per model: the language model and the vision projector (mmproj).
`tools/convert_hf_to_gguf.py` makes both from the Hugging Face checkpoint of any of the four models (numpy and the
`gguf` package, pinned in `tools/convert_requirements.txt`; no torch):

```sh
python tools/convert_hf_to_gguf.py path/to/DeepSeek-OCR --outdir models/
```

The language model can also have quantized weights (Q8_0, Q6_K, Q5_K, Q4_K); the mmproj stays bf16. See
[Quantized weights](#quantized-weights). llama.cpp's Q4_K_M and Q5_K_M files work too.

## Usage

```sh
build/ocr page.png --lm deepseek-ocr-bf16.gguf --mmproj mmproj-deepseek-ocr-bf16.gguf
```

The engine reads the model family from the GGUF. Prompt, tiling and repetition guard default to the release settings
of each model.

Unlimited-OCR and Unlimited-OCR-2 read several pages as one document: give the image paths in order.

```sh
build/ocr p1.png p2.png p3.png --lm unlimited-ocr-bf16.gguf --mmproj mmproj-unlimited-ocr-bf16.gguf
```

Unlimited-OCR reads the pages as the release's `infer_multi()` does: one 1024 view a page, the prompt
`<image>Multi page parsing.`, the repetition guard over the last 1024 tokens. Its output is the model's text with a
`<PAGE>` in front of each page; `--plain` gives the release's `result.md` layout without the picture links.

Unlimited-OCR-2's output is the model's raw layout blocks (`<PAGE><BLOCK>title<LEVEL1>[x1,y1,x2,y2]<FORK>...`), one `<PAGE>` per
page. The authors' `utils/process_unlimitedOCR2.py` (github.com/baidu/Unlimited-OCR) turns it into Markdown.

To read many pages that do not belong together, name a folder for the texts. Every image is then read on its own, a
folder stands for the PNG and JPEG files in it, and the text of `scans/p1.png` goes to `texts/p1.png.md`:

```sh
build/ocr scans/ --out texts/ --lm deepseek-ocr-bf16.gguf --mmproj mmproj-deepseek-ocr-bf16.gguf
```

Up to 8 pages are decoded together (`--places`), and each gets the text it gets alone. A page without room in the GPU
memory waits for another to end; one that fails is reported, and the others go on.

### Server

```sh
build/ocr serve --lm deepseek-ocr-bf16.gguf --mmproj mmproj-deepseek-ocr-bf16.gguf
```

It answers `POST /v1/chat/completions` on `http://127.0.0.1:8080` in OpenAI's format, whole or as a stream:

```python
import base64
from openai import OpenAI

image = base64.b64encode(open("page.png", "rb").read()).decode()
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="ocr", temperature=0, messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]}])
print(r.choices[0].message.content)
```

- One user message. Its images are the pages of one document, as `data:` URLs; the server opens no addresses and no paths.
- A request has one page for the DeepSeek models and at most 32 for the others, a body of 100 MiB and a text of 64 KiB at
  most. Decoded pages of all requests take 8 GiB at most; past that a request gets a 503.
- Text in the message replaces the model's default prompt. The place of the image is filled in unless the text has `<image>`.
- `max_tokens`, `stream`, `stream_options.include_usage` and the release servers' `images_config` and `custom_params` are
  read. A temperature other than 0 or `n` other than 1 is an error, other fields are ignored.
- `custom_params` sets the guards of one request: `ngram_size` and `window_size` (0 in either turns the repetition guard
  off), `whitelist_token_ids` (tokens it never bans), and for Unlimited-OCR-2 `max_page_tokens` (0: no limit),
  which turns the page guard on if the server runs without it. `page_token_id` and `eos_token_id` have to be the model's.
  What is left out keeps the default, any other name in it is an error.
- Requests are read together like the pages of a folder, and each gets the text it gets alone.
- It can be reached from this machine only, unless `--host` says otherwise. There is no password and no TLS.

| Option | |
|---|---|
| `--prompt text` | replace the default prompt |
| `--mode base` | one 1024 view instead of tiles; also `gundam` (tiles) and `auto` (default: tiles for one page, one view a page for several); DeepSeek-OCR also `tiny` (512), `small` (640) and `large` (1280), one view each; Unlimited-OCR refuses tiles for several pages |
| `--ctx n` | Unlimited-OCR: the cache's positions (default: it grows to the document, at most 32768); Unlimited-OCR-2: positions of a document at most, default 32768, up to 131072 (the cache grows to what it needs) |
| `--max-page-tokens n`, `--no-page-guard` | Unlimited-OCR-2: the page guard (as many `<PAGE>` as pages, 20000 tokens a page) |
| `--guard n`, `--guard-window n` | repetition guard; `--guard 0` turns it off |
| `--max-tokens n` | stop after n tokens |
| `--plain` | drop the grounding tags from the output; several pages of Unlimited-OCR: the `result.md` layout (not for Unlimited-OCR-2) |
| `--stats` | print token counts and timings to stderr; with `--out` a line per page and the total, with `serve` a line per request; their decode times include the work on pages read at the same time |
| `--kv-f32`, `--kv-f16` | the attention cache in f32 or f16; default f16, for Unlimited-OCR-2 f32 |
| `--out folder` | every image on its own, its text in this folder |
| `--places n` | with `--out` and `serve`: pages decoded together, 1 to 32, default 8 |
| `--host a`, `--port n`, `--queue n` | `serve`: where it listens (127.0.0.1, 8080), and how many requests wait at most (32) before others get a 503 |
| `--serve` | load once, then read one document a line from stdin (image paths separated by tabs) and answer each with `@@page <bytes>` and the text |

## Quantized weights

`ocr-quantize` makes a smaller language model from the bf16 file. Start with `q4m`:

```sh
build/ocr-quantize unlimited-ocr-bf16.gguf unlimited-ocr-q4m.gguf --preset q4m
```

| Preset | File | Speed, DGX Spark | Speed, RTX 4000 | Speed, M3 Max | Loss per token | |
|---|---|---|---|---|---|---|
| bf16 | 5.9 GB | 1 | 1 | 1 | 0 | the released weights |
| `q8` | 3.1 GB | 1.4 to 1.5x | 1.3x | 1.2 to 1.3x | 0.09 to 0.25 | closest to bf16 |
| `q6` | 2.5 GB | 1.6 to 1.7x | 1.4x | 1.2 to 1.3x | 0.5 to 1.5 | between `q8` and `q4m` |
| **`q4m`** | 1.9 GB | 1.7 to 1.8x | 1.4 to 1.5x | 1.2 to 1.3x | 1.3 to 4.1 | mixed types, the recommended small file |
| `q5` | 2.1 GB | 1.7 to 1.8x | 1.4x | 1.3 to 1.4x | 1.8 to 5.1 | `q4m` is smaller and loses less |
| `q4` | 1.7 GB | 1.8 to 2.1x | 1.5 to 1.6x | 1.3 to 1.5x | 6.4 to 17 | smallest, only for Unlimited-OCR-2 |

The ranges run over the four models. Speed: against bf16 on the same machine, two pages with `--serve`, timed from
outside. Loss: mean KL divergence from bf16 x 1000, on 34 pages (and 3 documents for the Unlimited-OCR models). On the
M3 Max `q6` is about as fast as `q8`.

GPU memory for one page on the RTX 4000 (SFF Ada, 20 GB): 3.8 to 4.4 GiB with `q4m` instead of 7.5 to 8.0 with bf16.

### Which file for what

| | Unlimited-OCR-2 | Unlimited-OCR | DeepSeek-OCR | DeepSeek-OCR-2 |
|---|---|---|---|---|
| Same output as the original model | bf16 | bf16 | bf16 | bf16 |
| Everyday pages | `q4m` | `q4m` | `q4m` | `q4m` |
| Documents of several pages | `q4m` | `q4m` | - | - |
| Large tables | `q4m` | `q4m`, better Unlimited-OCR-2 | `q4m` | `q4m` |
| Formulas | `q4m` | `q4m` | `q8` | `q4m` |
| Chinese | `q4m` | `q4m` | `q8` | bf16 |
| Smallest | `q4` | `q4m` | `q4m` | `q4m` |

Why not `q4m` everywhere, from the pages we tested:

- Unlimited-OCR, tables: on a three-page table of legal rules every file repeats or invents rows, bf16 too.
  Unlimited-OCR-2 reads that table well with every file.
- DeepSeek-OCR, formulas: on one page `q4m` and `q6` wrote `T(l)` for `T_{(l)}`. `q8` and `q5` did not.
- DeepSeek-OCR, Chinese: on one dense page bf16 and `q8` repeat the last sentence; `q4m`, `q6` and `q4` loop and lose most
  of the text. `q5` read it well, but with more loss per token than `q6` that is probably chance.
- DeepSeek-OCR, `--mode large`: on our test page `q4m` made slightly more errors than we allow and `q5` many more; `q8` and
  `q6` were as good as bf16.
- DeepSeek-OCR-2, Chinese: on that dense page every file repeats itself, bf16 the least. On another Chinese page `q4m` and
  `q6` left out the two boxes beside the text.
- Token limit: `q4` ran into it on a Chinese page with both DeepSeek models, `q5` on a three-page Chinese document with
  Unlimited-OCR. `q4` repeated itself on that document on Apple silicon.

These are few pages. Compare a file with bf16 on your own pages with `ocr-compare`.

### What `q4m` quantizes

The same in all four models. The layers are 0 to 11; layer 0 has a dense feed-forward block, layers 1 to 11 have 64 routed
experts and two shared ones, stored as one block.

| Group | Tensors | Layers | Type | bf16 | `q4m` |
|---|---|---|---|---|---|
| Token table | `token_embd` | - | Q4_K | 331 MB | 93 MB |
| Routed experts, up and gate | `ffn_up_exps`, `ffn_gate_exps` | 1-11 | Q4_K | 3230 MB | 908 MB |
| Routed experts, down | `ffn_down_exps` | 1-11 | Q5_K | 1615 MB | 634 MB |
| Shared experts | `ffn_up_shexp`, `ffn_gate_shexp`, `ffn_down_shexp` | 1-11 | Q6_K | 151 MB | 62 MB |
| Attention | `attn_q`, `attn_k`, `attn_v`, `attn_output` | 0-11 | Q6_K | 157 MB | 65 MB |
| Dense block | `ffn_up`, `ffn_gate`, `ffn_down` | 0 | Q6_K | 53 MB | 22 MB |
| Output head | `output` | - | Q6_K | 331 MB | 136 MB |
| Norms, expert router | `*_norm`, `ffn_gate_inp` | all | f32, kept | 4 MB | 4 MB |
| Attention routing, Unlimited-OCR-2 only | `dash_*` | 0-11 | bf16 and f32, kept | 8 MB | 8 MB |
| Vision encoder and projector | the mmproj file | - | kept | - | - |

The routed experts are most of the file, and a token uses only 6 of the 64. Their up and gate matrices lose little in four
bits, the down matrices more, so those get five. The head and the attention are small, but in four bits they cause about
half of the loss. The other presets use one type for all the groups that `q4m` quantizes. `q4m` is not llama.cpp's
Q4_K_M, which spreads its types differently.

Every file holds the rules it was made with (`ocr_engine.quantize.rules`). `--rules <file>` takes your own, one
`<tensor> <type>` a line, for example `blk.*.attn_v.weight Q8_0`; the first match decides, and every matrix needs a rule.

### Compared with llama.cpp

`q4m` in this engine against `Q4_K_M` in llama.cpp v1.2.0 on the DGX Spark. The two files are about the same size (1.93 and 1.95 GB).

| | Seconds a page, engine | llama.cpp | GPU memory, engine | llama.cpp | Loss per token, `q4m` | `Q4_K_M` |
|---|---|---|---|---|---|---|
| Unlimited-OCR | 4.1 to 6.4 | 5.1 to 7.8 | 3.6 GiB | 5.1 GiB | 3.2 | 10.9 |
| DeepSeek-OCR | 3.2 to 4.3 | 3.8 to 5.5 | 3.8 GiB | 4.5 GiB | 1.9 | 6.8 |
| DeepSeek-OCR-2 | 3.4 to 5.4 | 3.9 to 6.2 | 4.0 GiB | 5.8 GiB | 4.1 | 11.6 |

- Time: three pages, `ocr --serve` against a running `llama-server`, the same number of generated tokens, timed from outside,
  median of 6 runs. llama.cpp takes 12 to 27 % longer, with the same `Q4_K_M` file in both 15 to 30 %, with bf16 8 to 23 %.
- Memory: `llama-server` ran with `-c 8192` and reserves that cache at the start; the engine's cache grows with the page.
- Loss: as in the table above, both files run in this engine. `Q4_K_M` was made without an importance matrix.
- llama.cpp v1.2.0 runs Unlimited-OCR with full attention, not with the model's sliding window.

## Older NVIDIA cards

Cards below compute capability 8.0 (before Ampere) have no bf16 tensor cores. The engine computes in f32 there, and the
text is the same.

| Compute capability | Cards | CUDA | |
|---|---|---|---|
| 8.0 and newer | Ampere and later | 12 or 13 | tested on 8.9 (RTX 4000 SFF Ada) and 12.1 (DGX Spark) |
| 7.5 | Turing | 12 or 13 | builds, not tested |
| 7.0 | Volta | 12 | builds, not tested |
| 6.1 | Pascal | 12 | tested on a GTX 1080 Ti (11 GB) with CUDA 12.4 |
| 5.2 | Maxwell | 12 | builds, not tested |

GPU memory on the GTX 1080 Ti:

| | bf16 | `q4m` |
|---|---|---|
| DeepSeek-OCR, one page | 7.5 GiB | 3.8 GiB |
| DeepSeek-OCR, 4 pages together | 9.8 GiB | 6.1 GiB |
| DeepSeek-OCR-2, one page | 7.7 GiB | 4.0 GiB |
| Unlimited-OCR, one page | 8.0 GiB | 4.3 GiB |
| Unlimited-OCR-2, one page | 7.5 GiB | 3.8 GiB |

With Unlimited-OCR-2 in bf16 we ran documents of up to three pages. With `--out` and `serve`, a page without room
waits for another to end.

Against llama.cpp v1.2.0 on this card, timed from outside, median of 6 runs:

| | Engine | llama.cpp |
|---|---|---|
| DeepSeek-OCR, bf16, one page | 2.4 to 6.7 s | 3.0 to 8.3 s |
| DeepSeek-OCR-2, bf16, one page | 3.0 to 14.8 s | 4.8 to 15.3 s |
| Unlimited-OCR, bf16, one page | 4.0 to 17.7 s | 5.9 to 21.1 s |
| DeepSeek-OCR, `q4m` and `Q4_K_M`, one page | 2.1 to 5.6 s | 2.3 to 4.9 s |
| Unlimited-OCR, `q4m` and `Q4_K_M`, one page | 3.7 to 15.6 s | 4.0 to 14.3 s |
| DeepSeek-OCR, bf16, 12 pages, 4 together | 37.3 s | 49.7 s |
| DeepSeek-OCR, `q4m` and `Q4_K_M`, 12 pages, 4 together | 38.4 s | 29.5 s |

With bf16 the engine is faster on every page. With quantized weights llama.cpp is faster on most pages. `q4m` saves memory
here, but little time.

## Tests

```sh
ctest --test-dir build
```

The GPU tests compare against reference dumps from the Hugging Face models. The dumps are not in the repository; the
scripts in `tools/` make them. Set `-DENG_MODEL_DIR=` and `-DENG_GOLDENS=` to the folders holding the GGUF files and
the dumps.

## License

MIT. Bundled, pinned so that decoded pixels match the reference: [libjpeg-turbo](https://libjpeg-turbo.org) 3.1.4.1
(BSD-style), [zlib](https://zlib.net) 1.3.2 and [zlib-ng](https://github.com/zlib-ng/zlib-ng) 2.3.3 (zlib license), and
nine C files of [Pillow](https://python-pillow.org) 12.3.0's `libImaging`, unchanged (MIT-CMU, `third_party/pillow-12.3.0/LICENSE`).
The server uses [cpp-httplib](https://github.com/yhirose/cpp-httplib) 0.66.0 and
[nlohmann/json](https://github.com/nlohmann/json) 3.12.0, both MIT and unchanged. The build checks the SHA-256 of all of them
but Pillow's files.
