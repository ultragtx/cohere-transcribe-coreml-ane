"""Eval data: FLEURS zh/en/ja test (150 utterances each, seed 0), one 8-10 min stream per
language joined from 40 of them with pauses, and two 5 min AISHELL-4 meeting excerpts.
Downloads them from the Hugging Face Hub (google/fleurs, zhaochenyang20/AISHELL4) and writes
eval/data/short.jsonl (also split at 10 s: short_le10, short_gt10) and eval/data/long.jsonl: {"id","wav","lang","ref","dur"}."""
import csv, json, os, random, re, sys, tarfile
import numpy as np, soundfile as sf
from huggingface_hub import hf_hub_download

R = os.path.dirname(os.path.abspath(__file__))
OUT = f'{R}/data'


def get(repo, path):
    return hf_hub_download(repo, path, repo_type='dataset')

LANGS = {'zh': 'cmn_hans_cn', 'en': 'en_us', 'ja': 'ja_jp'}
N, STREAM_N, SR = 150, 40, 16000
os.makedirs(OUT, exist_ok=True)


def join(lang, parts):
    return (' ' if lang == 'en' else '').join(p.strip() for p in parts)


short, long = [], []
for lang, code in LANGS.items():
    rows = list(csv.reader(open(get('google/fleurs', f'data/{code}/test.tsv'), encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE))
    by_id = {}
    for r in rows:
        by_id.setdefault(r[0], []).append(r)
    rng = random.Random(0)
    ids = sorted(by_id)
    rng.shuffle(ids)
    pick = [rng.choice(by_id[i]) for i in ids[:N]]
    want = {r[1]: r for r in pick}
    got = {}
    with tarfile.open(get('google/fleurs', f'data/{code}/audio/test.tar.gz')) as tf:
        for m in tf:
            name = os.path.basename(m.name)
            if name in want:
                a, sr = sf.read(tf.extractfile(m), dtype='float32')
                assert sr == SR and a.ndim == 1, (name, sr, a.shape)
                got[name] = a
    for k, r in enumerate(pick):
        a = got[r[1]]
        wav = f'{OUT}/{lang}_{k:03d}.wav'
        sf.write(wav, a, SR, subtype='PCM_16')
        short.append({'id': f'{lang}_{k:03d}', 'wav': wav, 'lang': lang, 'ref': r[2], 'dur': round(len(a) / SR, 2)})
    # The stream: the first STREAM_N utterances with 0.8-1.6 s of silence between them.
    pieces, refs = [], []
    for r in pick[:STREAM_N]:
        pieces += [got[r[1]], np.zeros(int(rng.uniform(0.8, 1.6) * SR), np.float32)]
        refs.append(r[2])
    a = np.concatenate(pieces)
    wav = f'{OUT}/stream_{lang}.wav'
    sf.write(wav, a, SR, subtype='PCM_16')
    long.append({'id': f'stream_{lang}', 'wav': wav, 'lang': lang, 'ref': join(lang, refs), 'dur': round(len(a) / SR, 2)})
    print(lang, len(pick), 'utterances,', f'stream {len(a) / SR:.0f} s', flush=True)

# AISHELL-4: 5 min from 300 s, cut where no segment is speaking.
for k in (0, 1):
    meta = [json.loads(l) for l in open(get('zhaochenyang20/AISHELL4', 'validation/metadata.jsonl'))][k]
    segs = [(float(s), float(e), re.sub(r'<[^>]*>', '', t)) for s, _, t, e in
            re.findall(r'\[([\d.]+)\]\[(S\d+)\](.*?)\[([\d.]+)\]', meta['transcription'])]
    segs.sort()

    def free(t):
        return not any(s < t < e for s, e, _ in segs)

    def gap_after(t):
        while not free(t):
            t = min(e for s, e, _ in segs if s < t < e) + 0.05
        return t

    t0, t1 = gap_after(300.0), gap_after(600.0)
    ref = ''.join(x for s, e, x in segs if s >= t0 and e <= t1)
    a, sr = sf.read(get('zhaochenyang20/AISHELL4', f'validation/audio/val_00000{k}.flac'), dtype='float32', start=int(t0 * SR), stop=int(t1 * SR))
    assert sr == SR
    wav = f'{OUT}/aishell4_{k}.wav'
    sf.write(wav, a, SR, subtype='PCM_16')
    long.append({'id': f'aishell4_{k}', 'wav': wav, 'lang': 'zh', 'ref': ref, 'dur': round(len(a) / SR, 2)})
    print(f'aishell4_{k}: {t0:.1f}-{t1:.1f} s, {len(ref)} chars', flush=True)

le10 = [r for r in short if r['dur'] <= 10]
gt10 = [r for r in short if r['dur'] > 10]
for name, rows in (('short', short), ('short_le10', le10), ('short_gt10', gt10), ('long', long)):
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(short), 'short,', len(long), 'long')
