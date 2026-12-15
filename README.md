# ocr-engine

An inference engine for DeepSeek-OCR, DeepSeek-OCR-2, Unlimited-OCR and Unlimited-OCR-2, on Apple Metal and NVIDIA
CUDA.

The output matches the Hugging Face reference token for token, and it does not depend on the batch size or the load.
The engine reads the GGUF files that llama.cpp makes for these models. Unlimited-OCR-2 has no llama.cpp support; its
files come from the engine's own converter.

Work in progress.

## Requirements

- Apple silicon with Metal, or an NVIDIA GPU with compute capability 8.0 or newer (Ampere and later) and the CUDA toolkit
- CMake 3.20 or newer and a C++17 compiler

## Build

```sh
cmake -B build
cmake --build build -j
```

## Models

You need two bf16 GGUF files per model: the language model and the vision projector (mmproj). Convert them from the
Hugging Face checkpoints with llama.cpp's `convert_hf_to_gguf.py`; the mmproj needs `--mmproj`.

Unlimited-OCR and Unlimited-OCR-2 can also be converted with `tools/convert_hf_to_gguf.py` (numpy and the `gguf`
package, pinned in `tools/convert_requirements.txt`; no torch). It writes both files:

```sh
python tools/convert_hf_to_gguf.py path/to/Unlimited-OCR-2 --outdir models/
```

The language model can also have quantized weights (Q8_0, Q6_K, Q5_K, Q4_K); the mmproj stays bf16. `ocr-quantize` makes
such a file from the bf16 one, with one type for all matrices (`--preset q8|q6|q5|q4`) or a type per tensor
(`--rules`). llama.cpp's Q4_K_M and Q5_K_M files work too.

```sh
build/ocr-quantize unlimited-ocr-bf16.gguf unlimited-ocr-q4.gguf --preset q4
```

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

| Option | |
|---|---|
| `--prompt text` | replace the default prompt |
| `--mode base` | one 1024 view instead of tiles; also `gundam` (tiles) and `auto` (default: tiles for one page, one view a page for several); DeepSeek-OCR also `tiny` (512), `small` (640) and `large` (1280), one view each; Unlimited-OCR refuses tiles for several pages |
| `--ctx n` | Unlimited-OCR: the cache's positions (default: it grows to the document, at most 32768); Unlimited-OCR-2: positions of the document, default 32768, at most 131072 |
| `--max-page-tokens n`, `--no-page-guard` | Unlimited-OCR-2: the page guard (as many `<PAGE>` as pages, 20000 tokens a page) |
| `--guard n`, `--guard-window n` | repetition guard; `--guard 0` turns it off |
| `--max-tokens n` | stop after n tokens |
| `--plain` | drop the grounding tags from the output; several pages of Unlimited-OCR: the `result.md` layout (not for Unlimited-OCR-2) |
| `--stats` | print token counts and timings to stderr |
| `--kv-f32`, `--kv-f16` | the attention cache in f32 or f16; default f16, for Unlimited-OCR-2 f32 |
| `--serve` | load once, then read one document a line from stdin (image paths separated by tabs) and answer each with `@@page <bytes>` and the text |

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
