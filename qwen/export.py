"""Export Qwen3-ASR for the Neural Engine: export.py <hf_dir> <out_dir> [C] [Q].
encoder_w8.mlpackage, decoder_q{Q}_c{C}.mlpackage, decoder_q1_c{C}.mlpackage (fp16), plus
embed.f16 (token embeddings, fp16 rows) and config.json for the runtime."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, coremltools as ct
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
import qwen_ane as Q

d, out = sys.argv[1], sys.argv[2]
C = int(sys.argv[3]) if len(sys.argv) > 3 else 384
QN = int(sys.argv[4]) if len(sys.argv) > 4 else 16
# Optional decoder parts, "0-10,10-20,20-28": each a package of those layers, the last with
# the head; only Q=QN is exported then (the runtime decodes single tokens with it too).
PARTS = [tuple(map(int, p.split('-'))) for p in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
os.makedirs(out, exist_ok=True)
model = Qwen3ASRForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval()
lm = model.model.language_model
L, KV, HD, H = len(lm.layers), lm.config.num_key_value_heads, lm.config.head_dim, lm.config.hidden_size
target = getattr(ct.target, os.environ.get('CT_TARGET', 'macOS14'))
kw = dict(convert_to='mlprogram', minimum_deployment_target=target, compute_precision=ct.precision.FLOAT16,
          compute_units=ct.ComputeUnit.CPU_AND_NE)

if not os.path.exists(f'{out}/encoder_w8.mlpackage'):
    t = time.time()
    enc = Q.EncWin(model).eval()
    ex = (torch.zeros(1, 128, Q.WIN_FRAMES), torch.zeros(1, 1, 1, Q.WIN_TOKENS))
    with torch.no_grad():
        te = torch.jit.trace(enc, ex)
    m = ct.convert(te, inputs=[ct.TensorType('mel', shape=ex[0].shape, dtype=np.float32),
                               ct.TensorType('tok_mask', shape=ex[1].shape, dtype=np.float16)],
                   outputs=[ct.TensorType('audio', dtype=np.float16)], **kw)
    m.save(f'{out}/encoder_w8.mlpackage')
    print(f'encoder {time.time() - t:.0f}s', flush=True)

for q in ([] if PARTS else sorted({QN, 1})):
    path = f'{out}/decoder_q{q}_c{C}.mlpackage'
    if os.path.exists(path):
        continue
    t = time.time()
    dec = Q.DecQ(model, q, C).eval()
    ex = [torch.zeros(1, q, H), torch.arange(q, dtype=torch.int32), torch.zeros(1, 1, q, C + q)]
    ex += [torch.zeros(1, KV, C, HD) for _ in range(2 * L)]
    with torch.no_grad():
        td = torch.jit.trace(dec, tuple(ex))
    ins = [ct.TensorType('hidden', shape=(1, q, H), dtype=np.float16),
           ct.TensorType('position_ids', shape=(q,), dtype=np.int32),
           ct.TensorType('self_mask', shape=(1, 1, q, C + q), dtype=np.float16)]
    ins += [ct.TensorType(f'{c}_cache_{i}', shape=(1, KV, C, HD), dtype=np.float16) for i in range(L) for c in 'kv']
    outs = [ct.TensorType('token', dtype=np.int32)]
    outs += [ct.TensorType(f'new_{c}_{i}', dtype=np.float16) for i in range(L) for c in 'kv']
    m = ct.convert(td, inputs=ins, outputs=outs, **kw)
    m.save(path)
    print(f'decoder q{q} {time.time() - t:.0f}s', flush=True)

for pi, (a, b) in enumerate(PARTS or []):
    path = f'{out}/decoder_q{QN}_c{C}_p{pi}of{len(PARTS)}.mlpackage'
    if os.path.exists(path):
        continue
    t = time.time()
    last = pi == len(PARTS) - 1
    dec = Q.DecQ(model, QN, C, layers=(a, b), head=last).eval()
    n = b - a
    ex = [torch.zeros(1, QN, H), torch.arange(QN, dtype=torch.int32), torch.zeros(1, 1, QN, C + QN)]
    ex += [torch.zeros(1, KV, C, HD) for _ in range(2 * n)]
    with torch.no_grad():
        td = torch.jit.trace(dec, tuple(ex))
    ins = [ct.TensorType('hidden', shape=(1, QN, H), dtype=np.float16),
           ct.TensorType('position_ids', shape=(QN,), dtype=np.int32),
           ct.TensorType('self_mask', shape=(1, 1, QN, C + QN), dtype=np.float16)]
    ins += [ct.TensorType(f'{c}_cache_{i}', shape=(1, KV, C, HD), dtype=np.float16) for i in range(a, b) for c in 'kv']
    outs = [ct.TensorType('token' if last else 'hidden_out', dtype=np.int32 if last else np.float16)]
    outs += [ct.TensorType(f'new_{c}_{i}', dtype=np.float16) for i in range(a, b) for c in 'kv']
    m = ct.convert(td, inputs=ins, outputs=outs, **kw)
    m.save(path)
    del m, td, dec
    print(f'decoder part {pi} layers {a}-{b} {time.time() - t:.0f}s', flush=True)

emb = lm.embed_tokens.weight.detach().to(torch.float16).numpy()
emb.tofile(f'{out}/embed.f16')
proc = AutoProcessor.from_pretrained(d)
json.dump({'parts': [list(p) for p in PARTS] if PARTS else None, 'layers': L, 'kv_heads': KV, 'head_dim': HD, 'hidden': H, 'vocab': emb.shape[0], 'cache': C, 'q': QN,
           'eos': Q.EOS, 'prefix': Q.PREFIX, 'suffix_head': Q.SUFFIX_HEAD, 'asr_text': Q.ASR_TEXT,
           'lang': {k: Q.lang_ids(proc.tokenizer, k) for k in ['zh', 'en', 'ja', 'ko', 'yue']}},
          open(f'{out}/config.json', 'w'))
proc.tokenizer.save_pretrained(out)
print('done', flush=True)
