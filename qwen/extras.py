"""mel_filters.f32 [201,128] and vocab_bytes.json (id -> hex of its bytes; special tokens omitted) for the runtime."""
import sys, json, numpy as np
from transformers import AutoProcessor
d, out = sys.argv[1], sys.argv[2]
proc = AutoProcessor.from_pretrained(d)
np.asarray(proc.feature_extractor.mel_filters, dtype=np.float32).tofile(f'{out}/mel_filters.f32')
print('mel', np.asarray(proc.feature_extractor.mel_filters).shape)
tok = proc.tokenizer
special = set(tok.all_special_ids) | {i for t, i in tok.get_added_vocab().items()}
def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))
dec = {v: k for k, v in bytes_to_unicode().items()}
vocab = {}
for piece, i in tok.get_vocab().items():
    if i in special:
        continue
    try:
        vocab[i] = bytes(dec[c] for c in piece).hex()
    except KeyError:
        pass
json.dump(vocab, open(f'{out}/vocab_bytes.json', 'w'))
ids = tok.encode('消防救援人员 People 東京')
print(len(vocab), 'pieces; check:', bytes.fromhex(''.join(vocab[i] for i in ids)).decode())
