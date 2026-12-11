"""The torch wrappers (qwen_ane.py) against transformers' greedy decode: check_torch.py <hf_dir> <wav_dir> zh_000 en_001 ..."""
import sys, os, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
import qwen_ane as Q
d, data = sys.argv[1], sys.argv[2]
proc = AutoProcessor.from_pretrained(d)
model = Qwen3ASRForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval()
tok = proc.tokenizer
lm = model.model.language_model
C, QN = 384, 16
enc = Q.EncWin(model).eval()
dq, d1 = Q.DecQ(model, QN, C).eval(), Q.DecQ(model, 1, C).eval()
emb = lm.embed_tokens
R = Q.Runner(enc, dq, d1, lambda ids: emb(ids), len(lm.layers), lm.config.num_key_value_heads, lm.config.head_dim, C, QN)
for name in sys.argv[3:]:
    a, _ = sf.read(f'{data}/{name}.wav', dtype='float32')
    lang = name[:2]
    fe = proc.apply_transcription_request(a, language=lang)
    ids = fe['input_ids'][0].tolist()
    with torch.no_grad():
        ref = model.generate(**fe, max_new_tokens=200, do_sample=False)[0, len(ids):].tolist()
        mel, frames = Q.features(proc, a)
        aud = R.audio_embeddings(mel, frames)
        prompt = Q.PREFIX + [0] * aud.shape[0] + Q.SUFFIX_HEAD + Q.lang_ids(tok, lang) + [Q.ASR_TEXT]
        assert prompt[:9] == ids[:9] and prompt[9 + aud.shape[0]:] == ids[9 + aud.shape[0]:], (prompt[-12:], ids[-12:])
        e = emb(torch.tensor(prompt))
        e[9:9 + aud.shape[0]] = aud
        out = R.decode(e, len(prompt))
    ref = [t for t in ref if t != Q.EOS]
    print(name, 'audio tokens', aud.shape[0], 'equal' if out == ref else 'DIFF', len(out), len(ref), '|', tok.decode(out)[:60])
