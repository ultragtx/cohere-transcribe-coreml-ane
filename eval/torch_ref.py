"""Cohere Transcribe 2 in transformers, fp32 greedy: torch_ref.py <model_dir> <manifest.jsonl> <out.jsonl> [cpu|mps]."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import soundfile as sf, torch
import cohere_coreml as C

model_dir, manifest, out = sys.argv[1:4]
dev = sys.argv[4] if len(sys.argv) > 4 else 'cpu'
model, proc = C.load(model_dir)
model.to(dev)
done = set()
if os.path.exists(out):
    done = {json.loads(l)['id'] for l in open(out)}
with open(out, 'a') as f:
    for line in open(manifest):
        m = json.loads(line)
        if m['id'] in done:
            continue
        a, _ = sf.read(m['wav'], dtype='float32')
        fe = proc.apply_transcription_request(a, language=m['lang'])
        chunks = fe.pop('audio_chunk_index', None)
        fe = {k: v.to(dev) if hasattr(v, 'to') else v for k, v in fe.items()}
        t = time.time()
        with torch.no_grad():
            ids = model.generate(**fe, max_new_tokens=448, do_sample=False, num_beams=1)
        texts = proc.batch_decode(ids, skip_special_tokens=True)
        if chunks is not None and len(texts) > 1:  # a long recording comes back in chunks
            text = (' ' if m['lang'] == 'en' else '').join(x.strip() for x in texts)
        else:
            text = texts[0].strip()
        f.write(json.dumps({'id': m['id'], 'text': text, 'sec': round(time.time() - t, 2)}, ensure_ascii=False) + '\n')
        f.flush()
        print(m['id'], f'{time.time() - t:.1f}s', text[:60], flush=True)
