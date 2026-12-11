"""Qwen3-ASR in transformers, fp32 greedy: qwen_ref.py <hf_dir> <manifest.jsonl> <out.jsonl> [mps|cpu]."""
import json, os, sys, time
import soundfile as sf, torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
d, manifest, out = sys.argv[1:4]
dev = sys.argv[4] if len(sys.argv) > 4 else 'mps'
proc = AutoProcessor.from_pretrained(d)
model = Qwen3ASRForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval().to(dev)
done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
with open(out, 'a') as f:
    for line in open(manifest):
        m = json.loads(line)
        if m['id'] in done:
            continue
        a, _ = sf.read(m['wav'], dtype='float32')
        fe = proc.apply_transcription_request(a, language=m['lang'])
        n = fe['input_ids'].shape[1]
        fe = {k: v.to(dev) for k, v in fe.items()}
        t = time.time()
        with torch.no_grad():
            ids = model.generate(**fe, max_new_tokens=448, do_sample=False, num_beams=1)[0, n:].tolist()
        text = proc.decode(ids, return_format='transcription_only')
        f.write(json.dumps({'id': m['id'], 'text': text, 'sec': round(time.time() - t, 2)}, ensure_ascii=False) + '\n'); f.flush()
        print(m['id'], f'{time.time() - t:.1f}s', text[:50], flush=True)
