"""The Core ML step in transformers' streaming loop (its speaker cache and processor as the host): RTTM of a wav,
with the step on the Neural Engine. usage: check_nemotron3.py <step.mlpackage> <wav> <out.rttm> [L=541] [units=ane]"""
import os, sys, time, wave
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, coremltools as ct
from transformers import AutoProcessor
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import Nemotron3DiarizationSpeakerCache
from export_nemotron3 import load, MODEL

pkg, wav, out = sys.argv[1:4]
L = int(sys.argv[4]) if len(sys.argv) > 4 else 541
units = {'ane': ct.ComputeUnit.CPU_AND_NE, 'cpu': ct.ComputeUnit.CPU_ONLY, 'all': ct.ComputeUnit.ALL}[sys.argv[5] if len(sys.argv) > 5 else 'ane']
model = load()
proc = AutoProcessor.from_pretrained(MODEL)
proc.set_streaming_mode('low_latency')
step = ct.models.MLModel(pkg, compute_units=units)
w = wave.open(wav); sr = w.getframerate()
audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def chunks():
    yield proc(audio[: proc.num_samples_first_audio_chunk], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=True)
    m = proc.num_mel_frames_per_step
    s = proc.audio_chunk_start(m)
    while (e := s + proc.num_samples_per_audio_chunk) <= audio.shape[0]:
        yield proc(audio[s:e], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False)
        m += proc.num_mel_frames_per_step
        s = proc.audio_chunk_start(m)
    yield proc(audio[s:], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False, is_last_audio_chunk=True)


cache = Nemotron3DiarizationSpeakerCache(model.config.streaming_config)
silence = model.silence_embeds.detach()
logits, busy, n = [], 0.0, 0
with torch.inference_mode():
    for inp in chunks():
        ahead = int(inp.get('num_lookahead_frames', 0) or 0)
        emb = model.model.audio_tower.embedder(inp['input_features'].float())
        chunk_frames = emb.shape[1] - ahead
        x = torch.cat([cache.get_embeds(emb), emb], dim=1)
        k = x.shape[1]
        pad = np.zeros((1, L, 512), np.float32); pad[:, :k] = x.numpy()
        mask = np.zeros((1, L), np.float32); mask[:, :k] = 1
        t0 = time.time()
        lg = torch.from_numpy(step.predict({'embeds': pad, 'mask': mask})['logits'][:, : k * 8].astype(np.float32))
        busy += time.time() - t0; n += 1
        cache.update(x, lg, silence, chunk_frames)
        start = (k - emb.shape[1]) * 8
        logits.append(lg[:, start : start + chunk_frames * 8])
logits = torch.cat(logits, dim=1)
segs = proc.extract_speaker_dict(logits)[0]
uri = wav.split('/')[-1].split('.')[0]
with open(out, 'w') as f:
    for s in segs:
        f.write(f"SPEAKER {uri} 1 {s['Start']:.3f} {s['End'] - s['Start']:.3f} <NA> <NA> spk{s['Speaker']} <NA> <NA>\n")
print(f'steps={n} audio={len(audio) / sr:.0f}s step busy={busy:.0f}s ({busy / n * 1000:.1f} ms/step, {busy / (len(audio) / sr):.1%} of real time)', flush=True)
