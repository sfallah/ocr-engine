"""Oracle for the layout markup: re_match() of the release (modeling_unlimitedocr.py, the same in DeepSeek-OCR) for
the items, the eval's GROUNDING_TAG_RE for the stripped text. Texts: real outputs found under the goldens directory
plus seeded strings built from the pieces that matter.
usage: dump_post_goldens.py <goldens dir>"""
import ast, glob, os, random, re, struct, sys

REF_PATTERN = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'                    # re_match()
DET_PATTERN = r'(<\|det\|>\s*([A-Za-z_][\w-]*)\s*(\[[^\]]+\])\s*<\|/det\|>)'           # re_match()
GROUNDING_TAG_RE = re.compile(r"<\|(ref|det)\|>.*?<\|/\1\|>", re.DOTALL)                # llama_mtmd_eval.scoring


def boxes(text):
    # extract_coordinates_and_label() evals the text; here only what the models write counts: integers, 4 per box
    try:
        v = ast.literal_eval(text.strip())
    except Exception:
        return []
    if isinstance(v, list) and v and all(type(x) is int for x in v):
        v = [v]
    if not (isinstance(v, list) and v and all(isinstance(b, list) and len(b) == 4 and all(type(x) is int for x in b) for b in v)):
        return []
    if not re.fullmatch(r'[\[\]\d\s,+-]*', text):
        return []
    return [x for b in v for x in b]


def items(text):
    out = []
    for pat in (REF_PATTERN, DET_PATTERN):
        for m in re.finditer(pat, text, re.DOTALL):
            out.append((m.group(2), m.group(3), boxes(m.group(3)), len(text[:m.start()].encode()), len(text[:m.end()].encode())))
    return out


def fuzz(rng):
    pieces = ['<|ref|>', '<|/ref|>', '<|det|>', '<|/det|>', '<|ref|>title<|/ref|><|det|>[[1, 2, 3, 4]]<|/det|>', '<|det|>table [66, 49, 482, 235]<|/det|>',
              '<|det|>text[1,2,3,4]<|/det|>', '<|det|> image  [ 0 , 0 , 999 , 999 ] \n<|/det|>', '<|det|>a-b_c [1, 2, 3, 4]<|/det|>', '<|det|>7up [1, 2, 3, 4]<|/det|>',
              '<|ref|>x<|/ref|><|det|>[[1, 2, 3, 4], [5, 6, 7, 8]]<|/det|>', '<|ref|>y<|/ref|> <|det|>[[1, 2, 3, 4]]<|/det|>', '<|det|>t [1, 2, 3]<|/det|>',
              '<|det|>t [1, 2, 3, 4, 5]<|/det|>', '<|det|>t [1.5, 2, 3, 4]<|/det|>', '<|det|>t [[1, 2, 3, 4]]<|/det|>', '<|det|>t []<|/det|>', '<|det|>t [-1, +2, 3, 4]<|/det|>',
              '<table><tr><td>1</td></tr></table>', 'Some text. ', '\n', '\n\n', ' ', '[', ']', '[1, 2, 3, 4]', 'title', '<|', '|>', '<|ref|>a<|/ref|><|det|>b<|/det|>',
              '<|ref|><|/ref|><|det|><|/det|>', '<|det|>x [1,\n2, 3, 4]<|/det|>', 'caption ', '<|grounding|>']
    return ''.join(rng.choice(pieces) for _ in range(rng.randrange(1, 14)))


def main():
    root = sys.argv[1]
    out = os.path.join(root, 'post')
    os.makedirs(out, exist_ok=True)
    texts = []
    for path in sorted(glob.glob(os.path.join(out, '*.txt')) + glob.glob(os.path.join(root, '*', 'generated_text.txt'))):
        texts.append(open(path, encoding='utf-8').read())
    n_real = len(texts)
    rng = random.Random(11)
    texts += [fuzz(rng) for _ in range(4000)]
    n_items = 0
    with open(os.path.join(out, 'cases.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(texts)))
        for t in texts:
            def put(s):
                b = s.encode('utf-8')
                f.write(struct.pack('<i', len(b)) + b)
            put(t)
            put(GROUNDING_TAG_RE.sub('', t))
            it = items(t)
            n_items += len(it)
            f.write(struct.pack('<i', len(it)))
            for label, box_text, box, begin, end in it:
                put(label); put(box_text)
                f.write(struct.pack(f'<i{len(box)}i2i', len(box), *box, begin, end))
    print(f'{len(texts)} texts ({n_real} real outputs), {n_items} items -> {out}/cases.bin')


if __name__ == '__main__':
    main()
