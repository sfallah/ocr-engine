# Fox benchmark, English page OCR

The 112 English pages of the Fox benchmark with their ground-truth text, for comparing engine settings by CER.

- Source: https://huggingface.co/datasets/ucaslcl/Fox_benchmark_data, `focus_benchmark_test.zip`
  (dataset last modified 2024-05-27), downloaded 2026-12-01.
- License: CC BY-NC-SA 4.0 (dataset card).
- `images/`: `en_pdf_png/` of the zip, unchanged.
- `en_page_ocr.json`: the ground truth as shipped.
- `gt/<image>.txt`: the `gpt` turn of each entry of `en_page_ocr.json`, as plain text.
- `pages.txt`: the page names in numeric order.
