"""Test corpus and oracle for the tokenizer: the HF tokenizer, loaded and called the way the release does it.
Writes <goldens dir>/tok/{encode.bin,decode.bin,versions.txt}. With --verify it reads those files instead and
re-runs the oracle of the environment it is started in (the cross-check on the release pins, tokenizers 0.20.3).

All integers are little-endian int32, a string is its length and that many bytes.
  encode.bin  group count, group names, case count, then per case: group, flags, text, ids [, plain ids]
  decode.bin  case count, then per case: flags, ids, text [, text without specials]
ids = encode(text, add_special_tokens=False), plain ids = the same with split_special_tokens=True,
text = decode(ids), text without specials = decode(ids, skip_special_tokens=True).

Encode flags:
  1 INVALID     the text is not UTF-8, the oracle was given text.decode('utf-8', 'replace')
  2 DRIFT       the tokenizers version that wrote the file gives other ids: its regex engine has newer Unicode
                tables than the release's (14.0.0). The ids stored are those for 14.0.0, see Oracle.pinned.
  4 PLAIN       the plain ids differ from the ids and follow
  8 PLAIN_GGUF  the plain ids are those of a tokenizer without added tokens, which is what the GGUF allows:
                HF still splits the 14 added tokens it does not mark special, the GGUF types all of them control
Decode flags:
  1 SKIP        the text without specials differs and follows
  2 SKIP_GGUF   the same 14 tokens: HF keeps them with skip_special_tokens, the stored text drops them

usage: dump_tok_goldens.py <goldens dir> [--verify] [--hf-dir DIR] [--docs DIR] [--table FILE]"""
import argparse, hashlib, itertools, json, os, random, re, struct, sys, unicodedata
from array import array

INVALID, DRIFT, PLAIN, PLAIN_GGUF = 1, 2, 4, 8
SKIP, SKIP_GGUF = 1, 2
LLAMA = os.environ.get('LLAMA_CPP_DIR', os.path.expanduser('~/llama.cpp'))
HERE = os.path.dirname(os.path.abspath(__file__))

# the regexes core/tok.cpp writes out by hand
REGEXES = ['\\p{N}{1,3}',
           '[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+',
           '[!"#$%&\'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+']

PROMPTS = ['<image>\nFree OCR.', '<image>\n<|grounding|>Convert the document to markdown.', '<image>\ndocument parsing.',
           '<image>\nFree OCR. ', '<image>\n<|grounding|>Convert the document to markdown. ', '<image>\ndocument parsing. ',
           '<image>\n<|grounding|>OCR this image.', '<image>\nParse the figure.', '<image>\nDescribe this image in detail.',
           '<image>\nLocate <|ref|>xxxx<|/ref|> in the image.', '<image>Free OCR.', '<image>\n', '\nFree OCR.',
           '\n<|grounding|>Convert the document to markdown.', '\ndocument parsing.', 'Free OCR.', '<image>',
           '<|User|><image>\nFree OCR.<|Assistant|>', '<image>\n<image>\nFree OCR.']

PROSE = '''The quick brown fox jumps over the lazy dog. It's 5 o'clock; don't panic!
"Why," she asked, "would anyone pay $1,299.99 for that?" (He didn't answer.)
Mr. O'Neil's e-mail is john.o-neil_99@example.co.uk, see https://example.com/a/b?c=d&e=f#g or ftp://10.0.0.1:21/.
I'm, you're, he'd, they'll, we've, it's, o'er, 'tis, rock'n'roll, the dogs' bowls, 1990's.
state-of-the-art, well-known, e.g., i.e., etc., U.S.A., Ph.D., No. 5, vs., approx. 3.5%, 50-60 kg, -40°C, 1/2, 3:45pm
#include <stdio.h>
int main(int argc, char **argv) { for (size_t i = 0; i < n; ++i) { x[i] += a*b - c/d % e; } return 0; }
template <typename T> std::vector<T> f(const T & v) { return {v, v}; } // comment
def f(x, *args, **kwargs): return [y**2 for y in x if y != 0] or {'k': None}
if (a == b && c != d || !e) { s = "str\\n\\t\\"q\\""; p = &s[0]; q = p->next; r = a ? b : c; }
{"key": [1, 2.5, -3e10, true, false, null], "nested": {"a": "b\\u00e9"}}
SELECT * FROM t WHERE a >= 10 AND b <> 'x' ORDER BY c DESC LIMIT 5;
$ grep -rn --include='*.cpp' "foo(bar)" . | awk '{print $1}' > /tmp/out.txt 2>&1 &&  echo done
C:\\Users\\name\\file.txt ../relative/path.h ~/home/.config __init__.py CamelCaseName snake_case_name SCREAMING_CASE kebab-case-name
a_b_c__d ___ x.y.z a..b a...b a+b=c a-=1 a<<=2 !x ~y ^z |w| <a> </a> <br/> <!-- c --> &amp; &#x27; %d %5.2f %s {0} {name!r:>10}
TODO(user): fix   this    later...	tabs	here	 and  double  spaces  .
'''.split('\n')

SCRIPTS = '''Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich. Straße, Maßstab, Äpfel, Öl, Übung.
Portez ce vieux whisky au juge blond qui fume. L'œuvre « déjà vu » coûte 3,50 € — ça va ? Noël, façade, où.
El pingüino Wenceslao hizo kilómetros bajo exhaustiva lluvia y frío. ¿Cómo estás? ¡Muy bien! Año, niño.
À noite, vovô Kowalsky vê o ímã cair no pé do pingüim. Ação, coração, pães, não.
Pchnąć w tę łódź jeża lub ośm skrzyń fig. Zażółć gęślą jaźń.
Příliš žluťoučký kůň úpěl ďábelské ódy. Vypätá dcéra grófa Maxwella.
Pijamalı hasta yağız şoföre çabucak güvendi. İstanbul, ışık, IĞDIR, iğne.
Tất cả mọi người sinh ra đều được tự do và bình đẳng về nhân phẩm và quyền lợi.
Kæmi ný öxi hér, ykist þjófum nú bæði víl og ádrepa. Þórður, Ægir, Íslenska.
Съешь же ещё этих мягких французских булок, да выпей чаю. Ёлка, объём, №5.
Жебракують філософи при ґанку церкви в Гадячі, ще й шатро їхнє п'яне знаємо. Їжак, є.
Ξεσκεπάζω την ψυχοφθόρα βδελυγμία. Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν.
يولد جميع الناس أحراراً متساوين في الكرامة والحقوق. السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللهِ. ١٢٣٤٥ ـــ ؟ ، ؛
همهٔ افراد بشر آزاد به دنیا می‌آیند و از لحاظ حیثیت و حقوق با هم برابرند. ۱۲۳۴۵
כל בני האדם נולדו בני חורין ושווים בערכם ובזכויותיהם. בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם וְאֵת הָאָרֶץ׃
सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है। १२३४५ ॐ क्ष त्र ज्ञ
সমস্ত মানুষ স্বাধীনভাবে সমান মর্যাদা এবং অধিকার নিয়ে জন্মগ্রহণ করে। ১২৩৪৫
மனிதப் பிறவியினர் சகலரும் சுதந்திரமாகவே பிறக்கின்றனர். ௧௨௩ తెలుగు ಕನ್ನಡ മലയാളം ગુજરાતી ਪੰਜਾਬੀ
มนุษย์ทั้งหลายเกิดมามีอิสระและเสมอภาคกันในศักดิ์ศรีและสิทธิ ๑๒๓๔๕ ก็ น้ำ ที่ ผู้
ມະນຸດທຸກຄົນເກີດມາມີກຽດສັກສີ មនុស្សទាំងអស់កើតមកមានសេរីភាព လူတိုင်းသည် བོད་ཡིག་
모든 인간은 태어날 때부터 자유로우며 그 존엄과 권리에 있어 동등하다. ᄒᆞᆫ글 ㄱㄴㄷ ㅏㅑㅓ 한글123ABC
すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。ｶﾀｶﾅ　ひらがな・カタカナー々〆〇
人人生而自由，在尊严和权利上一律平等。他们赋有理性和良心，并应以兄弟关系的精神相对待。2024年1月5日，共3,500元（约￥500）。
人人生而自由，在尊嚴和權利上一律平等。「引號」『書名』、。！？；：（）【】《》〈〉—…·
Բոլոր մարդիկ ծնվում են ազատ ყველა ადამიანი იბადება თავისუფალი የሰው ልጅ ሁሉ ሲወለድ ᠮᠣᠩᠭᠣᠯ ᏣᎳᎩ ⴰⵎⴰⵣⵉⵖ ܣܘܪܝܝܐ ދިވެހި
e\u0301 a\u0308o\u0302u\u0303 n\u0303 Z\u0351\u0301a\u0337\u0334l\u0489g\u0336o\u035b\u035b\u035b q\u0307\u0323 \u0301x \u0308 \u0300\u0301\u0302 A\u030a\u0301ngstro\u0308m
'''.split('\n')

EMOJI = ['😀', '😀😃😄', '👍🏽', '👨‍👩‍👧‍👦', '🏳️‍🌈', '👩‍💻', '🧑🏿‍🤝‍🧑🏻', '❤️', '❤', '☺️', '☺︎', '1️⃣', '#️⃣', '*️⃣', '🇩🇪', '🇩🇪🇫🇷🇯🇵',
         '🏴󠁧󠁢󠁥󠁮󠁧󠁿', '©️', '®', '™', '✔', '✅', '⭐', '🔥', '🤷‍♀️', '🫠', '🪿', '🩷', 'ok👍', '👍ok', 'a 😀 b', '😀\n😀', '😀 ', ' 😀',
         '1😀2', '中😀文', '😀.', '.😀', '😀\u200d', '\u200d😀', '👨\u200d', '\ufe0f', '\u200d', '\u200d\u200d', '\ufe0f\u200d',
         '😀\ufe0f\ufe0f', '🇩', '🇩🇪🇫', '🏻', '🏻🏼🏽🏾🏿', '⌚️⏰', '♠♥♦♣', '◾▪️', '😀' * 40, '👨‍👩‍👧‍👦' * 12, 'I ❤️ NY 🗽!', '100% 💯']

MARKUP = ['''| Model | Params | CER |\n|:------|-------:|:---:|\n| v1    | 3.3B   | 0.2256 |\n| v2    | 3.4B   | 0.0107 |\n|       |        |     |\n''',
          '''|a|b|\n|-|-|\n|1|2|\n''', '| **bold** | `code` | [link](http://x.y) | ~~del~~ | $x^2$ |\n|---|---|---|---|---|\n',
          '''<table><tr><td>Name</td><td>Value</td></tr><tr><td>alpha</td><td>1.5</td></tr><tr><td></td><td>-</td></tr></table>''',
          '''<table>\n<tr>\n<td rowspan="2">A</td><td colspan="3">B &amp; C</td>\n</tr>\n<tr>\n<td>1</td> <td>2</td>\t<td>3</td>\n</tr>\n</table>\n''',
          '''<table border="1"><thead><tr><th>h1</th><th>h2</th></tr></thead><tbody><tr><td>x<br/>y</td><td><b>z</b></td></tr></tbody></table>''',
          '''\\( \\frac{a}{b} \\) and \\[ \\sum_{i=1}^{n} x_i^2 = \\int_0^\\infty e^{-x^2}\\,dx \\]''',
          '''$$E = mc^2$$ $\\alpha+\\beta\\geq\\gamma$ \\begin{align}\n a &= b + c \\\\\n \\mathbf{x} &= \\left( \\begin{matrix} 1 & 0 \\\\ 0 & 1 \\end{matrix} \\right)\n\\end{align}''',
          '''\\begin{tabular}{|l|c|r|}\n\\hline\nA & B & C \\\\\n\\hline\n1 & 2 & 3 \\\\\n\\hline\n\\end{tabular}''',
          '''\\mathrm{H}_2\\mathrm{O} \\quad x_{i,j}^{(k)} \\quad \\sqrt[3]{x} \\quad \\hat{y} \\quad \\overline{AB} \\quad 10^{-3}\\,\\mathrm{m/s^2} \\quad \\text{if } x>0''',
          '''<|ref|>title<|/ref|><|det|>[[102, 54, 890, 97]]<|/det|>\n# Annual Report 2024\n\n<|ref|>text<|/ref|><|det|>[[80, 120, 912, 310]]<|/det|>\nRevenue rose 12.5 % to 1,234.5 M EUR.\n\n<|ref|>table<|/ref|><|det|>[[80, 330, 912, 600]]<|/det|>\n<table><tr><td>Q1</td><td>301.2</td></tr><tr><td>Q2</td><td>298.7</td></tr></table>\n\n<|ref|>image<|/ref|><|det|>[[80, 620, 400, 900]]<|/det|>\n![](images/0.jpg)\n\n<|ref|>equation<|/ref|><|det|>[[420, 640, 900, 700]]<|/det|>\n\\[ a^2 + b^2 = c^2 \\]\n''',
          '''# Heading 1\n\n## Heading 2\n\n- item one\n- item two\n  - nested item\n    1. deep\n\n> quote\n\n```cpp\nint x = 0;\n```\n\n***\n\nText with *emphasis*, **strong**, `code`, [^1] footnote and a line break  \nhere.\n\n[^1]: note\n''']


TAGS = ['<td>', '</td>', '<tr>', '</tr>', '<td></td>', '<tr><td>', '</td></tr>', '<td >', '<td colspan=2>', '</td >', '<tdx>', '<TD>', '< td>', '<td', 'td>',
        '<tr', '</tr', '<th>', '<table>', '</table>', '<tr><td>1</td><td>2</td></tr>' * 50]


def read_table(path):
    """core/tok_unicode.inc -> {class: [(first, last)]}"""
    vals = [int(x, 16) for x in re.findall(r'0x[0-9a-f]+', open(path).read().split('{', 1)[1])]
    out = {k: [] for k in 'LMNPS'}
    for v, nxt in zip(vals, vals[1:] + [0x110000 << 3]):
        if v & 7:
            out['LMNPS'[(v & 7) - 1]].append((v >> 3, (nxt >> 3) - 1))
    return out, [v >> 3 for v in vals]


def corpus(docs, added, vocab, starts):
    """-> [(group, bytes)], no text twice. added: the added tokens, vocab: the bytes of the other tokens"""
    rng = random.Random(20261127)
    cases, seen = [], set()

    def add(group, *texts):
        for t in texts:
            raw = t if isinstance(t, bytes) else t.encode()
            if raw not in seen:
                seen.add(raw)
                cases.append((group, raw))

    punct = [chr(c) for c in range(0x21, 0x7f) if not chr(c).isalnum()]
    upunct = list('“”‘’«»‹›—–‐‑…•·§¶©®™°±×÷€£¥¢→←↑↓≤≥≠≈∞∑∏√∫∂∇∈∉⊂∪∩¬¦¨¯´¸¿¡‰′″※†‡⁂№℃℉Ω℮⅓⌘⎯─│┌█░■□▲△●○★☆♪♯✓✗，。！？；：（）【】「」『』、〜〰￥＄％＆＊＋－／＜＝＞＠［＼］＾＿｀｛｜｝～')

    add('prompt', *PROMPTS)
    add('empty', '')

    add('ascii', *PROSE, '\n'.join(PROSE), ' '.join(PROSE))
    for p in punct:
        for w in ['a', 'ab', 'Abc', 'z9', 'Hello', 'x1y', 'é', 'aé', '_a', 'a b']:
            add('ascii', p + w, w + p, p + p + w, ' ' + p + w, p + ' ' + w, w + p + w, w + ' ' + p + w, p + w + p, p + w + '\n', '\n' + p + w)

    for p in punct + upunct:
        for k in list(range(1, 10)) + [16, 33, 64]:
            add('punct', p * k, ' ' + p * k, p * k + ' ', p * k + '\n', p * k + '\r\n', p * k + '\n\n', ' ' + p * k + '\nx', 'a' + p * k + 'b', '  ' + p * k)
    for p, q in itertools.product(punct, punct):
        add('punct', p + q, ' ' + p + q + '\n', 'a' + p + q + 'b')
    for _ in range(3000):
        add('punct', ''.join(rng.choice(punct + upunct + [' ', '\n', 'a']) for _ in range(rng.randrange(1, 24))))

    odigits = list('٣३３๓²½Ⅷ①〇㉑৩௩') + ['\U0001d7d9', '\U00010107', '\U0001f101']
    for n in range(1, 41):
        d = ('1234567890' * 4)[:n]
        add('digits', d, 'a' + d, d + 'a', ' ' + d, d + ' ', d + '.' + d, '$' + d, d + '%', '-' + d, d + '\n', 'x' + d + 'y' + d, d + ',' + d[:3], d + '中', '中' + d,
            '0' * n, ' ' * 2 + d, d + ' ' * 2, d + '\u0301', '(' + d + ')', d + 'th', 'v' + d + '.' + d[:2] + '.' + d[:1])
    add('digits', '1,234,567.89', '3.14159', '1e10', '6.02e-23', '0x1F', '0b1010', '2024-01-05', '12:34:56', '+49 (0) 30 1234567', '1 2 3', '1 000 000', '1.2.3.4',
        '192.168.0.1', '№ 5', '5th', '1st2nd3rd', '00:00', '1/2', '50%', '$5', '5$', '#1', 'A4', 'B12', 'H2O', 'x2y3', '1a2b3c', '12ab34', '１２３４５', '１２３45')
    for o in odigits:
        for k in range(1, 6):
            add('digits', o * k, 'a' + o * k, o * k + 'a', '1' + o * k + '2', ' ' + o * k, o * k + '.', '12' + o + '34' + o * k)
    for _ in range(2000):
        add('digits', ''.join(rng.choice(list('0123456789') * 3 + odigits + list('a .,-\n中')) for _ in range(rng.randrange(1, 30))))

    edge = [0x4dff, 0x4e00, 0x4e01, 0x9fa4, 0x9fa5, 0x9fa6, 0x9fff, 0x303f, 0x3040, 0x3041, 0x3096, 0x3097, 0x3099, 0x309b, 0x309d, 0x309f, 0x30a0, 0x30a1,
            0x30fb, 0x30fc, 0x30ff, 0x3100, 0x3105, 0x3400, 0x20000, 0xf900, 0x3005, 0x3007, 0xff21, 0xff76, 0x3001, 0x3002, 0xac00, 0x31f0, 0x2e80]
    for b in map(chr, edge):
        add('cjk', b, b + b, 'a' + b, b + 'a', '中' + b, b + '中', '中' + b + '中', ' ' + b, b + ' ', '1' + b, b + '1', '。' + b, b + '。', 'あ' + b + 'ア', b + '\n', '\n' + b,
            '  ' + b, b + '  ', 'a' + b + 'b', b * 5, '中文' + b + 'かな' + b + 'カナ', b + '\u3099', '.' + b, b + '.', '<image>' + b, b + '<image>')
    for a, b in itertools.product(map(chr, edge), repeat=2):
        add('cjk', a + b, a + b + a)
    for n in [1, 2, 3, 5, 8, 13, 50, 200]:
        add('cjk', '中' * n, 'あ' * n, 'ア' * n, '中あア' * n, '한' * n, '中 ' * n, '中1' * n, '中a' * n, '中。' * n)
    for _ in range(3000):
        pool = [chr(rng.randrange(0x4e00, 0x9fa6)), chr(rng.randrange(0x3040, 0x3100)), chr(rng.choice(edge)), chr(rng.randrange(0x3000, 0x3040)),
                chr(rng.randrange(0xff00, 0xfff0)), chr(rng.randrange(0xac00, 0xd7a4)), chr(rng.randrange(0x3400, 0x4dc0)), rng.choice(list('a1 .\n，。'))]
        add('cjk', ''.join(rng.choice(pool) if rng.random() < 0.3 else chr(rng.randrange(0x4e00, 0x9fa6)) if rng.random() < 0.5 else rng.choice(pool[1:])
                           for _ in range(rng.randrange(1, 40))))

    add('scripts', *SCRIPTS, '\n'.join(SCRIPTS))
    for s in SCRIPTS:
        add('scripts', unicodedata.normalize('NFD', s), unicodedata.normalize('NFKC', s), s.upper(), *s.split(' '), *[' ' + w for w in s.split(' ')])
    marks = ['\u0301', '\u0308', '\u20dd', '\u093e', '\u0e31', '\u064e', '\u05b8', '\u3099', '\ufe0f', '\U000e0100', '\u0489', '\u1ab0']
    bases = ['', 'a', 'Z', '1', '.', ' ', '\n', '中', 'あ', '😀', '\u200d', 'a ', '$', '-', '\t', '\u00a0', 'й', 'क', '\x00', '12', '<image>']
    for m, b in itertools.product(marks, bases):
        add('scripts', b + m, b + m + m, b + m + 'a', m + b, 'a' + b + m + 'b', b + m + ' ', b + m + '\n', b + m + '1', b + m + '.', ' ' + b + m)

    add('emoji', *EMOJI, ' '.join(EMOJI), ''.join(EMOJI), '\n'.join(EMOJI))
    for _ in range(1500):
        add('emoji', ''.join(rng.choice(EMOJI + ['\u200d', '\ufe0f', '\ufe0e', ' ', 'a', '1', '\n', '\U0001f3fb', '\U0001f1e6', '\u20e3'])
                             for _ in range(rng.randrange(1, 12))))

    ws = [' ', '\t', '\n', '\r', '\u00a0', '\u3000', '\u2028', '\x0b', '\u200b', '\u0085']
    seqs = [''.join(c) for k in (1, 2, 3) for c in itertools.product(ws, repeat=k)]
    for w in seqs:
        for ctx in ['{}', 'a{}', '{}a', 'a{}b', '.{}.', '1{}2', '中{}文', 'a{}.', '.{}a', 'a{}1', '<image>{}<image>', 'a{}<image>', '<image>{}a']:
            add('whitespace', ctx.format(w))
    for w in [''.join(c) for k in (4, 5) for c in itertools.product(ws[:4], repeat=k)]:
        for ctx in ['{}', 'a{}', '{}a', 'a{}b', '.{}.', 'a{}<image>']:
            add('whitespace', ctx.format(w))
    for w in ['\x0c', '\x1c', '\x1f', '\u1680', '\u2000', '\u2003', '\u200a', '\u2029', '\u202f', '\u205f', '\ufeff', '\u180e', '\u2060', '\u00ad', '\x7f']:
        add('whitespace', w, w + w, 'a' + w, w + 'a', 'a' + w + 'b', ' ' + w, w + ' ', w + '\n', '\n' + w, 'a' + w + w + 'b', 'a ' + w + ' b', '.' + w + '.')
    add('whitespace', '  hello  ', '\thello\t', 'hello world  ', '  hello world', 'a\n\n\nb', 'a \n b', 'x \n', ' \n ', 'line1\r\nline2\r\n', 'a\r\rb', 'a\n\rb',
        'if x:\n    return 1\n\n\n    # c\n\telse:\n\t\tpass\n', 'a' + ' ' * 100 + 'b', 'a' + '\n' * 100 + 'b', ' ' * 1000, '\n' * 1000, ' \n' * 300, '\t ' * 300)

    key = ['<image>', '<|grounding|>', '<|ref|>', '<|/ref|>', '<|det|>', '<|/det|>', '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<｜▁pad▁｜>', '<|User|>',
           '<|Assistant|>', '<td>', '</td>', '<tr>', '</tr>', '<|EOT|>', '<｜User｜>', '<｜Assistant｜>', '<｜fim▁hole｜>', '<｜tool▁calls▁begin｜>',
           '<｜place▁holder▁no▁0｜>', '<｜place▁holder▁no▁79｜>', '<｜place▁holder▁no▁799｜>']
    for t in added:
        add('special', t, 'x' + t + 'y', ' ' + t + ' ', t + t, '\n' + t + '\n', '1' + t + '2', '  ' + t, t + '  ', '中' + t + '文')
    for t in key:
        for i in range(1, len(t)):
            add('special', t[:i], t[i:], 'a' + t[:i] + 'b', 'a' + t[i:] + 'b', t[:i] + ' ' + t[i:], t[:i] + t, t + t[i:], t[:i] + t[:i], t[:i] + '\n' + t[i:])
        add('special', t.upper(), t.lower(), '<' + t + '>', t[0] + t, t + t[-1], t.replace('|', '｜'), t.replace('｜', '|'), t.replace('▁', '_'), t.replace('▁', ' '),
            t.replace('<', '< '), t.replace('>', ' >'), t + '.', '.' + t, t + '1', t + 'a', 'a ' + t, t + ' a', t + '\n\n' + t, t * 7)
    add('special', *TAGS, '[PAD128827]', '[PAD129279]', '<｜place▁holder▁no▁800｜>', '<｜place▁holder▁no▁7｜><｜place▁holder▁no▁79｜>', '<|begin_of_sentence|>',
        '<|end▁of▁sentence|>', '<|endoftext|>', '<s>', '</s>', '<unk>', '<pad>', '<<image>>', '<image><image><image>', '<image>' * 1000, '<|im_start|>')
    filler = ['a', 'Hello', ' ', '  ', '\n', '1', '123', '中文', '.', ', ', '<', '>', '|', '<|', '|>', '</', 'image', 'ref', '｜', '▁', 'é', '😀', '\t']
    for _ in range(4000):
        add('special', ''.join(rng.choice(key if rng.random() < 0.3 else added if rng.random() < 0.1 else filler) for _ in range(rng.randrange(1, 16))))

    # single code points: planes 0 and 1 whole, both sides of every class boundary of the table, a sample of the rest
    cps = set(range(0x20000)) | set(range(0xe0000, 0xe0200)) | set(range(0x20000, 0x40000, 61)) | set(range(0x40000, 0x110000, 1021))
    for p in range(17):
        cps |= {p << 16 | o for o in (0, 1, 0xfffd, 0xfffe, 0xffff)}
    for s in starts:
        cps |= {s - 2, s - 1, s, s + 1}
    cps = [chr(c) for c in sorted(cps) if 0 <= c < 0x110000 and not 0xd800 <= c < 0xe000]
    add('single', *cps)
    # every sampled code point in the contexts where its class decides the pieces
    for i in range(0, len(cps), 16):
        add('probe', ''.join(f'a{c}b {c}\n \n{c}{c}{c}{c}  {c}.' for c in cps[i:i + 16]))
    for first in range(0, 0x110000, 64):
        plane = first >> 16
        if plane in (0, 1, 2, 3, 14) or first % (64 * 61) == 0:
            run = [chr(c) for c in range(first, first + 64) if not 0xd800 <= c < 0xe000]
            add('range', ''.join(run))
            if plane < 2:
                add('range', ' '.join(run))

    # short strings over one representative per class the regexes tell apart
    alpha = ['a', 'Z', 'é', '\u0301', '1', '²', '.', '$', '_', ' ', '\t', '\n', '\r', '\u00a0', '中', 'カ', '\u200d', '\x00', '😀', '<image>', '<', '\u3000']
    core = ['a', '\u0301', '1', '.', ' ', '\n', '\r', '\t', '中', '\u200d', '$', '<image>']
    for k in (1, 2, 3):
        add('grammar', *[''.join(c) for c in itertools.product(alpha, repeat=k)])
    add('grammar', *[''.join(c) for c in itertools.product(core, repeat=4)])
    for _ in range(20000):
        add('grammar', ''.join(rng.choice(alpha) for _ in range(rng.randrange(5, 13))))

    def wide():
        r = rng.random()
        if r < 0.25: return chr(rng.randrange(0x20, 0x7f))
        if r < 0.30: return rng.choice(ws)
        if r < 0.75:
            a, b = rng.choice([(0xa0, 0x250), (0x250, 0x370), (0x370, 0x400), (0x400, 0x530), (0x590, 0x600), (0x600, 0x700), (0x900, 0x980), (0xe00, 0xe80),
                               (0x1100, 0x1200), (0x2000, 0x2070), (0x2070, 0x2200), (0x2200, 0x2c00), (0x3000, 0x3100), (0x4e00, 0x9fb0), (0xac00, 0xd7a4),
                               (0xfe00, 0xfe70), (0xff00, 0xfff0), (0x300, 0x370), (0x1f300, 0x1fb00), (0x1d400, 0x1d800), (0x0, 0x20), (0x7f, 0xa0),
                               (0xe000, 0xe100), (0x10000, 0x10100), (0x20000, 0x20100), (0xe0000, 0xe0200), (0xf0000, 0xf0100), (0x660, 0x66a)])
            return chr(rng.randrange(a, b))
        c = rng.randrange(0x110000 - 0x800)
        return chr(c if c < 0xd800 else c + 0x800)

    for _ in range(4000):
        add('random', ''.join(chr(rng.randrange(0x20, 0x7f)) if rng.random() < 0.9 else rng.choice(' \n\t') for _ in range(rng.randrange(1, 200))))
    for _ in range(8000):
        add('random', ''.join(wide() for _ in range(rng.randrange(1, 120))))
    for _ in range(3000):
        add('random', ''.join(chr(c if c < 0xd800 else c + 0x800) for c in (rng.randrange(0x110000 - 0x800) for _ in range(rng.randrange(1, 60)))))
    words = [w for s in PROSE + SCRIPTS for w in s.split(' ') if w]
    for _ in range(4000):
        add('random', ''.join(rng.choice(words) + rng.choice([' ', ' ', ' ', '  ', '\n', '\n\n', ', ', '. ', '', '\t', ' <image>', '1', ' 42 ']) for _ in range(rng.randrange(1, 30))))
    add('random', *[''.join(wide() for _ in range(20000)) for _ in range(10)])

    # every token as a text, where merges across the pre-tokenizer's piece boundaries would show, and tokens strung together
    add('vocab', *vocab)
    for _ in range(30000):
        add('vocab', b''.join(rng.choice(vocab) for _ in range(rng.randrange(2, 7))))

    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(docs) for f in fs if f.endswith('.md'))
    assert len(files) > 20, docs
    for i, path in enumerate(files):
        text = open(path, encoding='utf-8').read()
        add('long', text, *text.split('\n\n'))
        if i % 4 == 0:
            add('long', *text.split('\n'), *[line + '\n' for line in text.split('\n')])
    add('long', *MARKUP, '\n\n'.join(MARKUP), 'a' * 100000, ' ' * 100000, '中' * 30000, '1' * 100000, '.' * 50000, 'ab' * 50000, 'a ' * 50000, 'é' * 30000,
        ' \n' * 30000, '😀' * 20000, 'The quick brown fox. ' * 5000, '\u0301' * 30000, '\u200d' * 30000)

    bad = [b'\x80', b'\xbf', b'\xc2', b'\xe0', b'\xf0', b'\xff', b'\xfe', b'\xc0\x80', b'\xc1\xbf', b'\xe0\x80\x80', b'\xe0\x9f\xbf', b'\xf0\x80\x80\x80',
           b'\xf0\x8f\xbf\xbf', b'\xed\xa0\x80', b'\xed\xbf\xbf', b'\xed\xa0\xbd\xed\xb8\x80', b'\xf4\x90\x80\x80', b'\xf5\x80\x80\x80', b'\xf8\x88\x80\x80\x80',
           b'\xe4\xb8', b'\xf0\x9f\x98', b'\xf0\x9f', b'\xc3', b'\xe4\xb8\xe4\xb8\xad', b'\xf0\x9f\x98\xf0\x9f\x98\x80', b'\xc3\xc3\xa9', b'\x80\x80\x80\x80',
           b'\xef\xbf\xbd', b'\xef\xbf', b'\xef\xbb\xbf', b'\xe2\x82', b'\xe2\x28\xa1', b'\xf0\x28\x8c\xbc', b'\xf0\x90\x28\xbc', b'\xf0\x28\x8c\x28']
    for b in bad + [bytes([i]) for i in range(0x80, 0x100)]:
        add('invalid', b, b'abc' + b + b'def', b + b + b, ' '.encode() + b, b + b'\n', '中'.encode() + b + '文'.encode(), b'<image>' + b + b'<image>', b'12' + b + b'34',
            b + 'é'.encode(), 'é'.encode()[:1] + b, b'<ima' + b + b'ge>', b'.' + b + b'.', b'a ' + b + b' b')
    for a, b in itertools.product(range(0xc0, 0x100, 3), range(0x70, 0xd0, 5)):
        add('invalid', bytes([a, b]), bytes([a, b, 0x80]), bytes([a, b, 0x80, 0x80, 0x41]))
    valid = ''.join(PROSE[:4] + SCRIPTS[:20]).encode()
    for _ in range(3000):
        r = rng.random()
        if r < 0.4:      # real text with a few bytes overwritten or cut out
            at = rng.randrange(len(valid) - 80)
            b = bytearray(valid[at:at + rng.randrange(1, 80)])
            for _ in range(rng.randrange(1, 4)):
                if rng.random() < 0.5: b[rng.randrange(len(b))] = rng.randrange(256)
                elif len(b) > 1: del b[rng.randrange(len(b))]
        elif r < 0.7:
            b = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40)))
        else:
            b = bytes(rng.choice([rng.randrange(0x80, 0x100), rng.randrange(0x80, 0xc0), rng.randrange(0x20, 0x7f), 0xe4, 0xf0, 0x9f]) for _ in range(rng.randrange(1, 40)))
        add('invalid', bytes(b))

    return cases


class Oracle:
    def __init__(self, hf_dir, table):
        import tokenizers, transformers
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        self.versions = f'tokenizers {tokenizers.__version__}\ntransformers {transformers.__version__}\n'
        self.hf = AutoTokenizer.from_pretrained(hf_dir)     # as the release: AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        assert self.hf.is_fast and not self.hf.clean_up_tokenization_spaces
        cfg = json.load(open(os.path.join(hf_dir, 'tokenizer.json')))
        assert json.loads(self.hf.backend_tokenizer.to_str()) == cfg, 'transformers changed the tokenizer while loading it'
        pre = cfg['pre_tokenizer']['pretokenizers']
        assert cfg['normalizer'] == {'type': 'Sequence', 'normalizers': []} and [p['type'] for p in pre] == ['Split'] * 3 + ['ByteLevel']
        assert [p['pattern']['Regex'] for p in pre[:3]] == REGEXES and all(p['behavior'] == 'Isolated' and not p['invert'] for p in pre[:3])
        assert pre[3] == {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': False}
        self.added = {a['id']: a for a in cfg['added_tokens']}
        # what core/tok.cpp relies on: no flag changes how a token is found, and no two added tokens can overlap,
        # so finding them in two rounds (not normalized, then normalized) is the same as in one
        assert not any(a['single_word'] or a['lstrip'] or a['rstrip'] for a in self.added.values())
        assert all(re.fullmatch('<[^<>]+>', a['content']) for a in self.added.values())
        self.nonspecial = set(i for i, a in self.added.items() if not a['special'])
        # GPT-2 byte-level alphabet: printable Latin-1 stands for itself, the other bytes are U+0100..U+0143
        own = [b for b in range(256) if 0x21 <= b <= 0x7e or 0xa1 <= b <= 0xff and b != 0xad]
        alphabet = {**{chr(b): b for b in own}, **{chr(0x100 + i): b for i, b in enumerate(b for b in range(256) if b not in own)}}
        self.vocab = {i: bytes(alphabet[c] for c in t) for t, i in cfg['model']['vocab'].items() if i not in self.added}

        # the same tokenizer with the regex classes spelled out from the table, so that its answers do not depend
        # on the Unicode version of the regex engine in this tokenizers build
        cls = {k: ''.join(f'\\x{{{a:x}}}-\\x{{{b:x}}}' for a, b in r) for k, r in table.items()}
        pinned = json.loads(json.dumps(cfg))
        for p in pinned['pre_tokenizer']['pretokenizers'][:3]:
            r = p['pattern']['Regex']
            r = r.replace('\\p{N}{1,3}', f'[{cls["N"]}]{{1,3}}')
            for k in 'LMPS':
                r = r.replace(f'\\p{{{k}}}', cls[k])
            assert '\\p' not in r
            p['pattern']['Regex'] = r
        self.pinned = Tokenizer.from_str(json.dumps(pinned))
        self.pinned_split = Tokenizer.from_str(json.dumps(pinned))
        self.pinned_split.encode_special_tokens = True
        pinned['added_tokens'] = []
        self.bare = Tokenizer.from_str(json.dumps(pinned))

        # code points this regex engine classifies differently from the table
        from tokenizers import Regex, normalizers
        cps = [c for c in range(2, 0x110000) if not 0xd800 <= c < 0xe000]
        s = ''.join(map(chr, cps))
        self.drift = set()
        for k, ranges in table.items():
            got = normalizers.Replace(Regex(f'\\p{{{k}}}'), '\x01').normalize_str(s)
            assert len(got) == len(s)
            want = set(c for a, b in ranges for c in range(a, b + 1))
            self.drift |= set(c for c, g in zip(cps, got) if (g == '\x01') != (c in want))

    @staticmethod
    def batch(f, texts):
        out = []
        for i in range(0, len(texts), 4096):
            out += f(texts[i:i + 4096])
        return out

    def native(self, texts, split=False):
        return self.batch(lambda t: self.hf(t, add_special_tokens=False, split_special_tokens=split)['input_ids'], texts)

    @staticmethod
    def raw(tok, texts):
        return Oracle.batch(lambda t: [e.ids for e in tok.encode_batch(t, add_special_tokens=False)], texts)

    def decode(self, ids):
        """-> (text, flags, text without specials)"""
        text = self.hf.decode(ids)
        skip = self.hf.decode([i for i in ids if i not in self.nonspecial], skip_special_tokens=True)
        return text, (SKIP if skip != text else 0) | (SKIP_GGUF if self.nonspecial.intersection(ids) else 0), skip


def pack_ids(ids):
    return struct.pack('<i', len(ids)) + array('i', ids).tobytes()


def pack_str(b):
    return struct.pack('<i', len(b)) + b


class Reader:
    def __init__(self, path):
        self.b, self.at = open(path, 'rb').read(), 0

    def i32(self):
        self.at += 4
        return struct.unpack_from('<i', self.b, self.at - 4)[0]

    def ids(self):
        n = self.i32()
        self.at += 4 * n
        return list(array('i', self.b[self.at - 4 * n:self.at]))

    def str(self):
        n = self.i32()
        self.at += n
        return self.b[self.at - n:self.at]


def dump(args, out, table, starts):
    o = Oracle(args.hf_dir, table)
    cases = corpus(args.docs, [o.added[i]['content'] for i in sorted(o.added)], [o.vocab[i] for i in sorted(o.vocab)], starts)
    texts = [raw.decode('utf-8', 'replace') for _, raw in cases]
    ids = o.raw(o.pinned, texts)
    native, native_split = o.native(texts), o.native(texts, split=True)
    split, bare = o.raw(o.pinned_split, texts), o.raw(o.bare, texts)
    assert o.hf(texts[::97])['input_ids'] == [[0] + i for i in native[::97]]      # all add_special_tokens does is the BOS

    groups = list(dict.fromkeys(g for g, _ in cases))
    count = {g: 0 for g in groups}
    n_flag = {INVALID: 0, DRIFT: 0, PLAIN: 0, PLAIN_GGUF: 0}
    dec, seen = [], set()

    def add_decode(seq):
        if tuple(seq) not in seen:
            seen.add(tuple(seq))
            dec.append((seq,) + o.decode(seq))

    with open(os.path.join(out, 'encode.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(groups)) + b''.join(pack_str(g.encode()) for g in groups) + struct.pack('<i', len(cases)))
        for i, (group, raw) in enumerate(cases):
            text = texts[i]
            flags = INVALID if text.encode() != raw else 0
            if native[i] != ids[i] or native_split[i] != split[i]:
                # only a code point this regex engine knows better than the table may make the pinned classes matter
                assert any(ord(c) in o.drift for c in text), repr(text[:80])
                flags |= DRIFT
            if bare[i] != ids[i]:
                flags |= PLAIN
            if bare[i] != split[i]:
                assert any(o.added[t]['content'] in text for t in o.nonspecial)       # nothing but those 14 tokens
                flags |= PLAIN | PLAIN_GGUF
            assert o.hf.decode(ids[i]) == text       # so the C++ test can hold decode(ids) against the text itself
            f.write(struct.pack('<2i', groups.index(group), flags) + pack_str(raw) + pack_ids(ids[i]) + (pack_ids(bare[i]) if flags & PLAIN else b''))
            count[group] += 1
            for k in n_flag:
                n_flag[k] += bool(flags & k)
            if flags & INVALID or any(t in o.added for t in ids[i]):
                add_decode(ids[i])

    # every id on its own, also the ones HF has no token for
    n_decode_cases = len(dec)
    for i in list(range(129300)) + [200000, 2 ** 31 - 1]:
        add_decode([i])
    rng = random.Random(7)
    byte_ids = sorted(i for i, b in o.vocab.items() if len(b) == 1)
    assert len(byte_ids) == 256
    high = sorted(i for i, b in o.vocab.items() if max(b) >= 0x80)
    added, nonspecial = sorted(o.added), sorted(o.nonspecial)

    def pick(r):
        if r < 0.2: return rng.choice(added)
        if r < 0.3: return rng.choice(nonspecial + [0, 1, 2, 128815, 128816, 128820])
        if r < 0.35: return rng.randrange(128827, 129280)
        if r < 0.4: return rng.randrange(129280, 140000)
        return rng.choice(high) if r < 0.6 else rng.randrange(3, 128000)

    for _ in range(6000):
        add_decode([rng.randrange(3, 128000) for _ in range(rng.randrange(1, 64))])
    for _ in range(8000):       # mostly ill-formed UTF-8
        add_decode([rng.choice(byte_ids) if rng.random() < 0.5 else rng.choice(high) if rng.random() < 0.8 else rng.randrange(3, 128000)
                    for _ in range(rng.randrange(1, 40))])
    for _ in range(6000):       # specials, the GGUF's padding entries, ids past the vocabulary
        add_decode([pick(rng.random()) for _ in range(rng.randrange(1, 40))])
    for i in rng.sample(range(len(cases)), 6000):       # real encodings cut where a character may be half done
        if len(ids[i]) > 1:
            a = rng.randrange(len(ids[i]))
            for seq in (ids[i][a:], ids[i][:a + 1], ids[i][::2], ids[i][::-1]):
                add_decode(seq[:400])
    n_dflag = {SKIP: 0, SKIP_GGUF: 0}
    with open(os.path.join(out, 'decode.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(dec)))
        for seq, text, flags, skip in dec:
            f.write(struct.pack('<i', flags) + pack_ids(seq) + pack_str(text.encode()) + (pack_str(skip.encode()) if flags & SKIP else b''))
            for k in n_dflag:
                n_dflag[k] += bool(flags & k)

    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    with open(os.path.join(out, 'versions.txt'), 'w') as f:
        f.write(f'python {sys.version.split()[0]}\n{o.versions}')
        f.write(f'tokenizer.json sha256 {sha(os.path.join(args.hf_dir, "tokenizer.json"))}\n')
        f.write(f'tokenizer_config.json sha256 {sha(os.path.join(args.hf_dir, "tokenizer_config.json"))}\n')
        f.write(f'core/tok_unicode.inc sha256 {sha(args.table)}\n')
        f.write(f'code points this regex engine classes differently from the table: {len(o.drift)}\n')
        f.write(f'encode cases {len(cases)}, {sum(len(r) for _, r in cases)} bytes, {sum(map(len, ids))} ids\n')
        f.write(''.join(f'  {g} {n}\n' for g, n in count.items()))
        f.write(f'  flags: invalid {n_flag[INVALID]}, drift {n_flag[DRIFT]}, plain {n_flag[PLAIN]}, plain_gguf {n_flag[PLAIN_GGUF]}\n')
        f.write(f'decode cases {len(dec)} ({n_decode_cases} from encode cases), flags: skip {n_dflag[SKIP]}, skip_gguf {n_dflag[SKIP_GGUF]}\n')
    print(open(os.path.join(out, 'versions.txt')).read(), end='')


def verify(args, out, table):
    o = Oracle(args.hf_dir, table)
    r = Reader(os.path.join(out, 'encode.bin'))
    for _ in range(r.i32()):
        r.str()
    cases = []
    for _ in range(r.i32()):
        _, flags = r.i32(), r.i32()
        raw, ids = r.str(), r.ids()
        cases.append((flags, raw.decode('utf-8', 'replace'), ids, r.ids() if flags & PLAIN else ids))
    texts = [c[1] for c in cases]
    native, split = o.native(texts), o.native(texts, split=True)
    bad = [i for i, c in enumerate(cases) if native[i] != c[2]]
    bad_plain = [i for i, c in enumerate(cases) if split[i] != c[3] and not c[0] & PLAIN_GGUF]
    n_drift = sum(bool(c[0] & DRIFT) for c in cases)
    fail = [i for i in bad + bad_plain if not cases[i][0] & DRIFT]
    print(f'{o.versions}regex engine: {len(o.drift)} code points classed differently from the table')
    print(f'encode: {len(cases)} cases, ids differ in {len(bad)}, plain ids in {len(bad_plain)} ({n_drift} cases carry the drift flag, {len(fail)} of the differing ones do not)')
    for i in fail[:10]:
        print('  ', repr(texts[i][:60]), native[i][:12], cases[i][2][:12])

    r = Reader(os.path.join(out, 'decode.bin'))
    n, bad_text, bad_skip = r.i32(), 0, 0
    for _ in range(n):
        flags, ids, text = r.i32(), r.ids(), r.str().decode()
        skip = r.str().decode() if flags & SKIP else text
        bad_text += o.hf.decode(ids) != text
        bad_skip += o.hf.decode(ids, skip_special_tokens=True) != skip and not flags & SKIP_GGUF
    print(f'decode: {n} cases, text differs in {bad_text}, text without specials in {bad_skip}')
    sys.exit(1 if fail or bad_text or bad_skip else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('goldens')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--hf-dir', default=os.path.join(LLAMA, 'tmp/dsocr-debug/DeepSeek-OCR-hub-code'))
    ap.add_argument('--docs', default=os.path.join(LLAMA, 'docs'))
    ap.add_argument('--table', default=os.path.normpath(os.path.join(HERE, '..', 'core', 'tok_unicode.inc')))
    args = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    assert sys.byteorder == 'little'
    out = os.path.join(args.goldens, 'tok')
    os.makedirs(out, exist_ok=True)
    table, starts = read_table(args.table)
    if args.verify:
        verify(args, out, table)
    else:
        dump(args, out, table, starts)


if __name__ == '__main__':
    main()
