"""Error rates: score.py <manifest.jsonl> <name=results.jsonl>... ; CER for zh/ja, WER for en.
Normalised on both sides: NFKC, lower case, simplified Chinese, Chinese/Japanese numerals
to digits run by run, punctuation and spaces dropped; English through Whisper's normaliser."""
import json, re, sys, unicodedata
import cn2an, zhconv
from whisper_normalizer.english import EnglishTextNormalizer

EN = EnglishTextNormalizer()
NUM = re.compile('[零〇一二两三四五六七八九十百千万亿]+')


def num(m):
    try:
        v = cn2an.cn2an(m.group(0), 'smart')
        return str(int(v)) if float(v).is_integer() else str(v)
    except Exception:
        return m.group(0)


def tokens(text, lang):
    if lang == 'en':  # Whisper's normaliser drops bracketed text: keep the words
        return EN(re.sub(r'[()\[\]{}<>]', ' ', text)).split()
    s = unicodedata.normalize('NFKC', text).lower()
    if lang == 'zh':
        s = zhconv.convert(s, 'zh-cn')
    s = NUM.sub(num, s)
    s = re.sub(r'(\d+(?:\.\d+)?)%', r'百分之\1', s) if lang == 'zh' else s
    return [c for c in s if unicodedata.category(c)[0] in 'LN']


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main():
    items = {m['id']: m for m in map(json.loads, open(sys.argv[1]))}
    systems = [a.split('=', 1) for a in sys.argv[2:]]
    groups = sorted({m['id'].rsplit('_', 1)[0] if m['id'].startswith('aishell4') else (m['lang'] if not m['id'].startswith('stream') else m['id']) for m in items.values()})
    rows, worst = [], {}
    for name, path in systems:
        res = {r['id']: r for r in map(json.loads, open(path))}
        tot = {}
        for mid, m in items.items():
            g = 'aishell4' if mid.startswith('aishell4') else (mid if mid.startswith('stream') else m['lang'])
            ref = tokens(m['ref'], m['lang'])
            hyp = tokens(res[mid]['text'], m['lang']) if mid in res else None
            e, n = (edits(ref, hyp), len(ref)) if hyp is not None else (len(ref), len(ref))
            t = tot.setdefault(g, [0, 0, 0, 0])
            t[0] += e; t[1] += n; t[2] += 1; t[3] += hyp is None
            worst.setdefault(name, []).append((e / max(1, n), mid, m['ref'], res.get(mid, {}).get('text', '<missing>')))
        rows.append((name, tot))
    gs = sorted({g for _, t in rows for g in t})
    print('| system | ' + ' | '.join(f'{g} ({"WER" if "en" in g else "CER"})' for g in gs) + ' |')
    print('|---|' + '---|' * len(gs))
    for name, tot in rows:
        cells = []
        for g in gs:
            e, n, k, miss = tot.get(g, [0, 0, 0, 0])
            cells.append(f'{100 * e / max(1, n):.2f}%' + (f' ({miss} missing)' if miss else ''))
        print(f'| {name} | ' + ' | '.join(cells) + ' |')
    for name, w in worst.items():
        w.sort(reverse=True)
        print(f'\n## {name}: worst')
        for r, mid, ref, hyp in w[:3]:
            print(f'- {mid} {100 * r:.0f}%\n  ref: {ref[:120]}\n  hyp: {hyp[:120]}')


main()
