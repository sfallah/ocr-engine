"""Oracle for the repetition guard: transformers' NoRepeatNGramLogitsProcessor (what HF generate applies for
no_repeat_ngram_size), the windowed processor of DeepSeek-OCR's vLLM pipeline, and the windowed processor
Unlimited-OCR's infer() applies.
usage: dump_guard_goldens.py <goldens dir>"""
import os, random, struct, sys
from typing import List
import torch
from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor as HFNoRepeat


class WindowedNoRepeat:
    # __call__ body from DeepSeek-OCR-vllm/process/ngram_norepeat.py (github.com/deepseek-ai/DeepSeek-OCR)
    def __init__(self, ngram_size: int, window_size: int = 100, whitelist_token_ids: set = None):
        self.ngram_size = ngram_size
        self.window_size = window_size
        self.whitelist_token_ids = whitelist_token_ids or set()

    def __call__(self, input_ids: List[int], scores: torch.FloatTensor) -> torch.FloatTensor:
        if len(input_ids) < self.ngram_size:
            return scores

        current_prefix = tuple(input_ids[-(self.ngram_size - 1):])

        search_start = max(0, len(input_ids) - self.window_size)
        search_end = len(input_ids) - self.ngram_size + 1

        banned_tokens = set()
        for i in range(search_start, search_end):
            ngram = tuple(input_ids[i:i + self.ngram_size])
            if ngram[:-1] == current_prefix:
                banned_tokens.add(ngram[-1])

        banned_tokens = banned_tokens - self.whitelist_token_ids

        if banned_tokens:
            scores = scores.clone()
            for token in banned_tokens:
                scores[token] = -float("inf")

        return scores


class SlidingWindowNoRepeatNgramProcessor:
    # from modeling_unlimitedocr.py (huggingface.co/baidu/Unlimited-OCR)
    def __init__(self, ngram_size, window, whitelist_token_ids=None):
        self.ngram_size = ngram_size
        self.window = window
        self.whitelist = set(whitelist_token_ids) if whitelist_token_ids else set()

    def __call__(self, input_ids, scores):
        for batch_idx in range(input_ids.shape[0]):
            sequence = input_ids[batch_idx].tolist()
            if len(sequence) < self.ngram_size:
                continue
            search_start = max(0, len(sequence) - self.window)
            search_end = len(sequence) - self.ngram_size + 1
            if search_end <= search_start:
                continue
            if self.ngram_size > 1:
                current_prefix = tuple(sequence[-(self.ngram_size - 1):])
            else:
                current_prefix = tuple()
            banned = set()
            for idx in range(search_start, search_end):
                ngram = sequence[idx:idx + self.ngram_size]
                if self.ngram_size == 1 or tuple(ngram[:-1]) == current_prefix:
                    banned.add(ngram[-1])
            banned.difference_update(self.whitelist)
            for token_id in banned:
                scores[batch_idx, token_id] = float('-inf')
        return scores


def banned_of(scores):
    return torch.nonzero(torch.isinf(scores.flatten())).flatten().tolist()


def history(rng, vocab, length):
    # random tokens with planted repeats, so that long n-grams recur
    h = []
    while len(h) < length:
        if h and rng.random() < 0.4:
            a = rng.randrange(len(h))
            h += h[a:a + rng.randrange(1, 40)]
        else:
            h += [rng.randrange(vocab) for _ in range(rng.randrange(1, 12))]
    return h[:length]


def main():
    out = os.path.join(sys.argv[1], 'guard')
    os.makedirs(out, exist_ok=True)
    rng = random.Random(7)
    cases = []
    for _ in range(2400):
        vocab = rng.choice([3, 8, 40, 300])
        hist = history(rng, vocab, rng.choice([0, 1, 2, 5, 19, 20, 34, 35, 36, 90, 91, 200, 400]))
        n = rng.choice([1, 2, 3, 5, 8, 20, 30, 35])
        scores = torch.zeros(1, 300)
        kind = rng.randrange(3)
        if kind == 0:
            ban = banned_of(HFNoRepeat(n)(torch.tensor([hist], dtype=torch.long), scores)) if hist else []
            cases.append((n, 0, [], hist, ban))
        elif kind == 1:
            window = rng.choice([1, 5, 30, 90, 128, 1000])
            white = set(rng.sample(range(vocab), rng.randrange(0, min(vocab, 4))))
            ban = banned_of(SlidingWindowNoRepeatNgramProcessor(n, window, white)(torch.tensor([hist], dtype=torch.long), scores.clone())) if hist else []
            cases.append((n, window, sorted(white), hist, ban))
        elif n == 1:                           # the vLLM class is not defined for n = 1 (its prefix slice is the whole list)
            continue
        else:
            window = rng.choice([1, 5, 30, 90, 100, 1000])
            white = set(rng.sample(range(vocab), rng.randrange(0, min(vocab, 4))))
            ban = banned_of(WindowedNoRepeat(n, window, white)(hist, scores[0]))
            cases.append((n, window, sorted(white), hist, ban))
    # Unlimited-OCR as it runs: 35-grams over prompt + output, window 128 for a page and 1024 for a document. The
    # history ends with the first 34 tokens of a 35-gram that starts `back` tokens before its end: banned if that start
    # is inside the window.
    rng = random.Random(8)
    for pages, window, backs in ((1, 128, (69, 127, 128, 129, 400)), (2, 1024, (69, 200, 1023, 1024, 1025, 1500)),
                                 (15, 1024, (69, 1023, 1024, 1025, 3000))):
        prompt = [0] + [299] * (273 * pages) + [rng.randrange(1, 299) for _ in range(4)]
        for length in (0, 40, 600, 2000):
            for back in backs:
                seg = [rng.randrange(1, 299) for _ in range(35)]
                hist = prompt + [rng.randrange(1, 299) for _ in range(length)]
                hist += seg + [rng.randrange(1, 299) for _ in range(back - 69)] + seg[:34]
                ban = banned_of(SlidingWindowNoRepeatNgramProcessor(35, window)(torch.tensor([hist], dtype=torch.long), torch.zeros(1, 300)))
                assert (seg[34] in ban) == (back <= window)
                cases.append((35, window, [], hist, ban))
    with open(os.path.join(out, 'cases.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(cases)))
        for n, window, white, hist, ban in cases:
            f.write(struct.pack('<2i', n, window))
            for t in (white, hist, ban):
                f.write(struct.pack(f'<i{len(t)}i', len(t), *t))
    nz = sum(1 for c in cases if c[4])
    print(f'{len(cases)} cases, {nz} with bans -> {out}/cases.bin')


if __name__ == '__main__':
    main()
