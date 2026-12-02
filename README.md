# ocr-engine

An inference engine for DeepSeek-OCR and Unlimited-OCR, on Apple Metal and NVIDIA CUDA.

The output matches the Hugging Face reference token for token, and it does not depend on the batch size or the load.
The engine reads the GGUF files that llama.cpp makes for these models.

Work in progress. DeepSeek-OCR-2 and Unlimited-OCR-2 are not supported yet.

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

## Usage

```sh
build/ocr page.png --lm deepseek-ocr-bf16.gguf --mmproj mmproj-deepseek-ocr-bf16.gguf
```

The engine reads the model family from the GGUF. Prompt, tiling and repetition guard default to the release settings
of each model.

| Option | |
|---|---|
| `--prompt text` | replace the default prompt |
| `--mode base` | one 1024 view instead of tiles |
| `--guard n`, `--guard-window n` | repetition guard; `--guard 0` turns it off |
| `--max-tokens n` | stop after n tokens |
| `--plain` | drop the grounding tags from the output |
| `--stats` | print token counts and timings to stderr |
| `--kv-f32` | keep the attention cache in f32 |
| `--serve` | load once, then read one image path a line from stdin and answer each with `@@page <bytes>` and the text |

## Tests

```sh
ctest --test-dir build
```

The GPU tests compare against reference dumps from the Hugging Face models. The dumps are not in the repository; the
scripts in `tools/` make them. Set `-DENG_MODEL_DIR=` and `-DENG_GOLDENS=` to the folders holding the GGUF files and
the dumps.

## License

MIT. Bundled: [libjpeg-turbo](https://libjpeg-turbo.org) 3.1.4.1 (BSD-style), pinned so that decoded pixels match the
reference, and [stb_image](https://github.com/nothings/stb) (public domain / MIT).
