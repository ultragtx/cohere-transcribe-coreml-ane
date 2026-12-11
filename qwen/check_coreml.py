"""The exported packages against transformers' greedy decode: check_coreml.py <hf_dir> <out_dir> <wav_dir> zh_000 en_001 ..."""
import sys, os, json, time, torch, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coremltools as ct
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
import qwen_ane as Q
d, mdir, data = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(f'{mdir}/config.json'))
C, QN, L = cfg['cache'], cfg['q'], cfg['layers']
proc = AutoProcessor.from_pretrained(d)
model = Qwen3ASRForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval()
tok = proc.tokenizer
cu = ct.ComputeUnit.CPU_AND_NE
enc_m = ct.models.MLModel(f'{mdir}/encoder_w8.mlpackage', compute_units=cu)
dq_m = ct.models.MLModel(f'{mdir}/decoder_q{QN}_c{C}.mlpackage', compute_units=cu)
d1_m = ct.models.MLModel(f'{mdir}/decoder_q1_c{C}.mlpackage', compute_units=cu)
def enc(mel, mask):
    o = enc_m.predict({'mel': mel.numpy().astype(np.float32), 'tok_mask': mask.numpy().astype(np.float16)})
    return torch.from_numpy(o['audio'].astype(np.float32))
def dec(m):
    def f(hid, pos, mask, *cache):
        ins = {'hidden': hid.numpy().astype(np.float16), 'position_ids': pos.numpy().astype(np.int32), 'self_mask': mask.numpy().astype(np.float16)}
        for i in range(L):
            ins[f'k_cache_{i}'] = cache[2 * i].numpy().astype(np.float16); ins[f'v_cache_{i}'] = cache[2 * i + 1].numpy().astype(np.float16)
        o = m.predict(ins)
        outs = [torch.from_numpy(o['token'].astype(np.int64))]
        for i in range(L):
            outs += [torch.from_numpy(o[f'new_k_{i}'].astype(np.float32)), torch.from_numpy(o[f'new_v_{i}'].astype(np.float32))]
        return outs
    return f
emb = model.model.language_model.embed_tokens
R = Q.Runner(enc, dec(dq_m), dec(d1_m), lambda ids: emb(ids), L, cfg['kv_heads'], cfg['head_dim'], C, QN)
for name in sys.argv[4:]:
    a, _ = sf.read(f'{data}/{name}.wav', dtype='float32')
    lang = name[:2]
    fe = proc.apply_transcription_request(a, language=lang)
    ids = fe['input_ids'][0].tolist()
    with torch.no_grad():
        ref = [t for t in model.generate(**fe, max_new_tokens=200, do_sample=False)[0, len(ids):].tolist() if t != Q.EOS]
        mel, frames = Q.features(proc, a)
        t = time.time()
        aud = R.audio_embeddings(mel, frames)
        prompt = Q.PREFIX + [0] * aud.shape[0] + Q.SUFFIX_HEAD + Q.lang_ids(tok, lang) + [Q.ASR_TEXT]
        e = emb(torch.tensor(prompt)); e[9:9 + aud.shape[0]] = aud
        out = R.decode(e, len(prompt))
        dt = time.time() - t
    same = sum(1 for x, y in zip(out, ref) if x == y)
    print(name, 'equal' if out == ref else f'DIFF at {next((i for i,(x,y) in enumerate(zip(out,ref)) if x!=y), min(len(out),len(ref)))}', len(out), len(ref), f'{dt:.1f}s |', tok.decode(out)[:50], '|', tok.decode(ref)[:50] if out != ref else '')
