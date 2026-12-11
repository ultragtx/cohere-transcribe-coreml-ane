"""A decoder split into parts against the torch layers, layer by layer: check_parts.py <hf_dir> <out_dir> <zh.wav>."""
import sys, os, json, torch, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coremltools as ct
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
import qwen_ane as Q
d, mdir, wav = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(f'{mdir}/config.json')); C, QN, parts = cfg['cache'], cfg['q'], cfg['parts']
proc = AutoProcessor.from_pretrained(d)
model = Qwen3ASRForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval()
lm = model.model.language_model; KV, HD = cfg['kv_heads'], cfg['head_dim']
a, _ = sf.read(wav, dtype='float32')
fe = proc.apply_transcription_request(a, language='zh')
with torch.no_grad():
    emb = model.model.get_input_embeddings()(fe['input_ids'])
    aud = model.model.get_audio_features(fe['input_features'], fe['input_features_mask'], return_dict=True).pooler_output
    mask_a = fe['input_ids'] == model.config.audio_token_id
    emb[mask_a] = aud
hid = torch.zeros(1, QN, emb.shape[-1]); n = min(QN, emb.shape[1]); hid[0, :n] = emb[0, :n]
pos = torch.arange(QN, dtype=torch.int32)
m = torch.full((1, 1, QN, C + QN), Q.NEG)
for r in range(QN): m[0, 0, r, C:C + r + 1] = 0
h_t, h_c = hid, hid
for pi, (a0, b0) in enumerate(parts):
    last = pi == len(parts) - 1
    tm = Q.DecQ(model, QN, C, layers=(a0, b0), head=last).eval()
    cache = [torch.zeros(1, KV, C, HD) for _ in range(2 * (b0 - a0))]
    with torch.no_grad(): ot = tm(h_t, pos, m, *cache)
    cm = ct.models.MLModel(f'm17_q8c/decoder_q{QN}_c{C}_p{pi}of{len(parts)}.mlpackage', compute_units=ct.ComputeUnit.CPU_AND_NE)
    ins = {'hidden': h_c.numpy().astype(np.float16), 'position_ids': pos.numpy(), 'self_mask': m.numpy().astype(np.float16)}
    for i in range(a0, b0):
        ins[f'k_cache_{i}'] = np.zeros((1, KV, C, HD), np.float16); ins[f'v_cache_{i}'] = np.zeros((1, KV, C, HD), np.float16)
    oc = cm.predict(ins)
    if last:
        print('tokens torch', ot[0][0, :n].tolist()[-6:], 'coreml', oc['token'][0, :n].tolist()[-6:])
    else:
        hc = torch.from_numpy(oc['hidden_out'].astype(np.float32))
        print(f'part {pi}: torch max {ot[0][0,:n].abs().max():.0f} coreml max {hc[0,:n].abs().max():.0f} nan {torch.isnan(hc).any().item()} inf {torch.isinf(hc).any().item()} maxdiff {(ot[0][0,:n]-hc[0,:n]).abs().max():.1f}')
        h_t, h_c = ot[0], hc
