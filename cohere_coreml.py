"""Cohere Transcribe 2 (Nano, 2B) exported to Core ML for realtime refreshes on the Neural Engine.

encoder_<T>: mel [1,T,128] + feature_length -> per decoder layer cross-attention K/V.
decoder_q<Q>: Q tokens per call over an external KV cache of C slots; outputs the greedy token at each
position and the Q positions' new K/V, which the host writes into the cache.

usage: cohere_coreml.py --model-dir <hf dir> --wav <16 kHz wav> [--start s --secs s --lang zh] [--export --out dir]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as M

NEG = -1e4


def _rms_forward(self, x):
    # fp16-safe: x/rms(x) == xs/rms(xs) for xs = x / max|x|, whose squares stay <= 1 (2B's
    # residual reaches ~6.6e3, whose square overflows fp16). x*x, not pow (FluidAudio #1242).
    xs = x / x.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    var = (xs * xs).mean(-1, keepdim=True)
    return self.weight * (xs * torch.rsqrt(var + 1e-6))


M.CohereAsrV2RMSNorm.forward = _rms_forward


def _enc_attn_forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
    # Static reshapes (unflatten/flatten), so tracing records no runtime sizes.
    q = self.q_norm(self.q_proj(hidden_states).unflatten(-1, (self.q_proj.out_features // self.head_dim, self.head_dim))).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).unflatten(-1, (self.k_proj.out_features // self.head_dim, self.head_dim))).transpose(1, 2)
    v = self.v_proj(hidden_states).unflatten(-1, (self.v_proj.out_features // self.head_dim, self.head_dim)).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = rope(q, cos[:, None], sin[:, None]), rope(k, cos[:, None], sin[:, None])
    if self.num_key_value_groups > 1:
        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)
    w = q @ k.transpose(2, 3) * self.scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = torch.softmax(w, dim=-1)
    return self.o_proj((w @ v).transpose(1, 2).flatten(-2)), None


M.CohereAsrV2EncoderAttention.forward = _enc_attn_forward


def load(model_dir):
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    proc = AutoProcessor.from_pretrained(model_dir)
    return model, proc


def rope_tables(rotary, n):
    """cos/sin for positions 0..n-1, computed in fp32 and kept as constants: in a traced fp16 graph the
    angles (up to n rad) lose ~n/2048 rad of resolution (Earshot keeps its rotary subgraph in fp32 too)."""
    with torch.no_grad():
        cos, sin = rotary(torch.zeros(1, dtype=torch.float32), torch.arange(n)[None])
    return cos.float(), sin.float()


def enc_frames(frames):
    """Encoder frames for `frames` mel frames: three stride-2 convolutions."""
    for _ in range(3):
        frames = (frames - 1) // 2 + 1
    return frames


def rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class EncoderXK(nn.Module):
    def __init__(self, model, frames):
        super().__init__()
        cos, sin = rope_tables(model.model.encoder.rotary_emb, enc_frames(frames))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.enc = model.model.encoder
        self.proj = model.model.multi_modal_projector
        self.layers = model.model.decoder.layers

    def forward(self, input_features, feature_length):
        T = input_features.shape[1]
        mask = (torch.arange(T)[None, :] < feature_length[:, None]).float()
        h = self.enc.subsampler(input_features, mask)
        Fr = h.shape[1]
        out_len = self.enc._get_subsampling_output_length(feature_length)
        valid = torch.arange(Fr)[None, :] < out_len[:, None]
        attn = (1.0 - valid.float())[:, None, None, :] * NEG
        conv_mask = valid[:, None, None, :]
        pe = (self.cos, self.sin)
        for layer in self.enc.layers:
            h = layer(h, attention_mask=attn, conv_mask=conv_mask, position_embeddings=pe)
        h = self.proj(self.enc.out_norm(h))
        outs = []
        for layer in self.layers:
            a = layer.encoder_attn
            k = a.k_norm(a.k_proj(h).unflatten(-1, (a.k_proj.out_features // a.head_dim, a.head_dim))).transpose(1, 2)
            v = a.v_proj(h).unflatten(-1, (a.v_proj.out_features // a.head_dim, a.head_dim)).transpose(1, 2)
            outs += [k, v]
        return tuple(outs)


class DecoderQ(nn.Module):
    def __init__(self, model):
        super().__init__()
        d = model.model.decoder
        self.embed, self.layers, self.norm = d.embed_tokens, d.layers, d.norm
        cos, sin = rope_tables(d.rotary_emb, 1024)
        self.register_buffer("cos_tab", cos[0], persistent=False)
        self.register_buffer("sin_tab", sin[0], persistent=False)
        self.out = model.proj_out
        # GQA without repeat_interleave: the KV heads are tiled (cat), so query
        # head j*G+g moves to g*KV+j; q_proj rows and o_proj columns follow.
        self.q_projs, self.o_projs = nn.ModuleList(), nn.ModuleList()
        for layer in self.layers:
            sa = layer.self_attn
            nh, kvh, hd = sa.q_proj.out_features // sa.head_dim, sa.k_proj.out_features // sa.head_dim, sa.head_dim
            g = nh // kvh
            perm = [j * g + r for r in range(g) for j in range(kvh)]
            q = nn.Linear(sa.q_proj.in_features, sa.q_proj.out_features, bias=False)
            q.weight.data = sa.q_proj.weight.data.view(nh, hd, -1)[perm].reshape(nh * hd, -1).clone()
            o = nn.Linear(sa.o_proj.in_features, sa.o_proj.out_features, bias=sa.o_proj.bias is not None)
            o.weight.data = sa.o_proj.weight.data.view(-1, nh, hd)[:, perm].reshape(-1, nh * hd).clone()
            if sa.o_proj.bias is not None:
                o.bias.data = sa.o_proj.bias.data.clone()
            self.q_projs.append(q)
            self.o_projs.append(o)
            self.group = g

    def forward(self, input_ids, position_ids, self_mask, cross_mask, *kv):
        n = len(self.layers)
        cross, cache = kv[: 2 * n], kv[2 * n:]
        x = self.embed(input_ids)
        Q = x.shape[1]
        cos = F.embedding(position_ids, self.cos_tab)[:, None]
        sin = F.embedding(position_ids, self.sin_tab)[:, None]
        new = []
        for i, layer in enumerate(self.layers):
            sa = layer.self_attn
            r = x
            h = layer.input_layernorm(x)
            qp = self.q_projs[i]
            q = sa.q_norm(qp(h).unflatten(-1, (qp.out_features // sa.head_dim, sa.head_dim))).transpose(1, 2)
            k = sa.k_norm(sa.k_proj(h).unflatten(-1, (sa.k_proj.out_features // sa.head_dim, sa.head_dim))).transpose(1, 2)
            v = sa.v_proj(h).unflatten(-1, (sa.v_proj.out_features // sa.head_dim, sa.head_dim)).transpose(1, 2)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            new += [k, v]
            kk = torch.cat((cache[2 * i], k), dim=2)
            vv = torch.cat((cache[2 * i + 1], v), dim=2)
            kk = torch.cat([kk] * self.group, dim=1)
            vv = torch.cat([vv] * self.group, dim=1)
            w = torch.softmax(q @ kk.transpose(2, 3) * sa.scaling + self_mask, dim=-1)
            x = r + self.o_projs[i]((w @ vv).transpose(1, 2).flatten(-2))
            ca = layer.encoder_attn
            r = x
            h = layer.post_attention_layernorm(x)
            q = ca.q_norm(ca.q_proj(h).unflatten(-1, (ca.q_proj.out_features // ca.head_dim, ca.head_dim))).transpose(1, 2)
            w = torch.softmax(q @ cross[2 * i].transpose(2, 3) * ca.scaling + cross_mask, dim=-1)
            x = r + ca.o_proj((w @ cross[2 * i + 1]).transpose(1, 2).flatten(-2))
            x = x + layer.mlp(layer.final_layernorm(x))
        logits = self.out(self.norm(x))
        return (torch.argmax(logits, dim=-1).to(torch.int32), *new)


def prompt_ids(proc, lang="zh", mode="verbatim"):
    tok = proc.tokenizer
    toks = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", f"<|{lang}|>"]
    return [tok.convert_tokens_to_ids(t) for t in toks]


def features(proc, audio, T):
    fe = proc.feature_extractor
    f = fe(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, dither=0.0)
    mel = f["input_features"]
    n = int(f["attention_mask"].sum())
    out = torch.zeros(1, T, 128)
    m = min(T, mel.shape[1])
    out[:, :m] = mel[:, :m]
    return out, min(n, T)


class Runner:
    """Greedy decode with Q-token verification of guessed tokens, then 1-token steps.

    `call(name, feeds)` runs one model; numpy in, numpy out, so torch and Core ML share it."""

    def __init__(self, call, n_layers, kv_heads, head_dim, C, Q, eos, F_frames, vocab=16384):
        self.call, self.L, self.H, self.D, self.C, self.Q, self.eos, self.F = call, n_layers, kv_heads, head_dim, C, Q, eos, F_frames
        self.vocab = vocab
        self.calls = {"q": 0, "q1": 0}

    def decode(self, cross, valid_frames, prompt, guess, budget):
        L, H, D, C = self.L, self.H, self.D, self.C
        cache = [np.zeros((1, H, C, D), np.float16) for _ in range(2 * L)]
        cmask = np.full((1, 1, 1, self.F), NEG, np.float16)
        cmask[..., :valid_frames] = 0
        n = 0  # cache slots filled
        out = []

        def run(ids, Q):
            nonlocal n
            ids = list(ids) + [0] * (Q - len(ids))
            m = np.full((1, 1, Q, C + Q), NEG, np.float16)
            m[..., :, :n] = 0
            for r in range(Q):
                m[0, 0, r, C:C + r + 1] = 0
            feeds = {"input_ids": np.array([ids], np.int32),
                     "position_ids": np.arange(n, n + Q, dtype=np.int32)[None],
                     "self_mask": m, "cross_mask": cmask}
            for i in range(L):
                feeds[f"cross_k_{i}"], feeds[f"cross_v_{i}"] = cross[2 * i], cross[2 * i + 1]
                feeds[f"k_cache_{i}"], feeds[f"v_cache_{i}"] = cache[2 * i], cache[2 * i + 1]
            res = self.call("q1" if Q == 1 else "q", feeds)
            self.calls["q1" if Q == 1 else "q"] += 1
            return res

        def keep(res, count):
            nonlocal n
            for i in range(L):
                for j, name in ((0, "k"), (1, "v")):
                    cache[2 * i + j][:, :, n:n + count] = res[f"new_{name}_{i}"][:, :, :count]
            n += count

        # Prompt + guesses, Q at a time: keep each position while its prediction agrees.
        seq = list(prompt) + list(guess[: max(0, budget)])
        pos, nxt = 0, None
        while pos < len(seq):
            chunk = seq[pos:pos + self.Q]
            res = run(chunk, self.Q)
            pred = res["token"][0]
            if not all(0 <= int(t) < self.vocab for t in pred[:len(chunk)]):
                raise ValueError(f"decoder returned invalid tokens {pred[:len(chunk)].tolist()}")
            ok = len(chunk)
            for r in range(len(chunk)):
                idx = pos + r  # pred[r] is the token after seq[idx]
                if idx + 1 < len(seq) and idx + 1 >= len(prompt) and pred[r] != seq[idx + 1]:
                    ok = r + 1
                    break
            keep(res, ok)
            nxt = int(pred[ok - 1])
            accepted_out = seq[len(prompt):pos + ok]
            if ok < len(chunk) or pos + ok == len(seq):
                out = list(accepted_out)
                break
            pos += ok
        # Then one token at a time.
        while nxt != self.eos and len(out) < budget and n < C:
            out.append(nxt)
            res = run([nxt], 1)
            keep(res, 1)
            nxt = int(res["token"][0][0])
            if not 0 <= nxt < self.vocab:
                raise ValueError(f"decoder returned invalid token {nxt}")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--secs", type=float, default=10)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--cache", type=int, default=128)
    ap.add_argument("--q", type=int, default=16)
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", default="build")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--coreml", action="store_true")
    ap.add_argument("--units", default="ane")
    args = ap.parse_args()

    model, proc = load(args.model_dir)
    cfg = model.config.decoder_config
    L, H, D, XH = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, cfg.num_attention_heads
    eos = model.config.eos_token_id
    audio, sr = sf.read(args.wav, dtype="float32")
    clip = audio[int(args.start * sr):int((args.start + args.secs) * sr)]
    prompt = prompt_ids(proc, args.lang)

    # Reference: transformers' own greedy decode.
    fe = proc.apply_transcription_request(clip, language=args.lang)
    fe.pop("audio_chunk_index", None)
    with torch.no_grad():
        ref = model.generate(**fe, max_new_tokens=200, do_sample=False, num_beams=1)
    ref_ids = ref[0].tolist()
    print("reference:", proc.tokenizer.decode(ref_ids, skip_special_tokens=True))

    enc, dec = EncoderXK(model, args.frames).eval(), DecoderQ(model).eval()
    mel, n = features(proc, clip, args.frames)
    flen = torch.tensor([n], dtype=torch.int32)
    with torch.no_grad():
        cross = [t.numpy().astype(np.float16) for t in enc(mel, flen)]
    Fr = cross[0].shape[2]
    valid = int(model.model.encoder._get_subsampling_output_length(flen.long())[0])

    def torch_call(name, feeds):
        with torch.no_grad():
            args_ = [torch.from_numpy(feeds["input_ids"]).long(), torch.from_numpy(feeds["position_ids"]).long(),
                     torch.from_numpy(feeds["self_mask"]).float(), torch.from_numpy(feeds["cross_mask"]).float()]
            args_ += [torch.from_numpy(feeds[f"cross_{c}_{i}"]).float() for i in range(L) for c in "kv"]
            args_ += [torch.from_numpy(feeds[f"{c}_cache_{i}"]).float() for i in range(L) for c in "kv"]
            o = dec(*args_)
        res = {"token": o[0].numpy()}
        for i in range(L):
            res[f"new_k_{i}"], res[f"new_v_{i}"] = o[1 + 2 * i].numpy().astype(np.float16), o[2 + 2 * i].numpy().astype(np.float16)
        return res

    run = Runner(torch_call, L, H, D, args.cache, args.q, eos, Fr)
    ours = run.decode(cross, valid, prompt, [], 150)
    print("wrapper  :", proc.tokenizer.decode(ours, skip_special_tokens=True))
    ref_out = ref_ids[len(prompt):] if ref_ids[:len(prompt)] == prompt else ref_ids
    while ref_out and ref_out[-1] in (eos, model.config.pad_token_id):
        ref_out = ref_out[:-1]
    print("ref prefix is prompt:", ref_ids[:len(prompt)] == prompt, ref_ids[:8])
    print("tokens equal (no guess):", ours == ref_out[:len(ours)] and len(ours) == len(ref_out), len(ours), len(ref_out))
    run2 = Runner(torch_call, L, H, D, args.cache, args.q, eos, Fr)
    again = run2.decode(cross, valid, prompt, ours[:-3] + [5, 6, 7], 150)
    print("with guesses equal:", again == ours, run2.calls)

    if args.coreml:
        run_coreml(args, mel, flen, prompt, ours, L, H, D, eos, Fr, valid, proc)
    if not args.export:
        return
    import coremltools as ct
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    target = getattr(ct.target, os.environ.get("CT_TARGET", "macOS14"))
    if not (out / f"encoder_{args.frames}.mlpackage").exists():
        with torch.no_grad():
            te = torch.jit.trace(enc, (mel, flen))
        enc_ml = ct.convert(
            te, inputs=[ct.TensorType("input_features", shape=(1, args.frames, 128), dtype=np.float32),
                        ct.TensorType("feature_length", shape=(1,), dtype=np.int32)],
            outputs=[ct.TensorType(f"cross_{c}_{i}", dtype=np.float16) for i in range(L) for c in "kv"],
            convert_to="mlprogram", minimum_deployment_target=target,
            compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
        enc_ml.save(str(out / f"encoder_{args.frames}.mlpackage"))
        print(f"encoder exported in {time.time() - t0:.0f}s")
    for Q in sorted({args.q, 1}):
        C = args.cache
        ex = [torch.zeros(1, Q, dtype=torch.long), torch.zeros(1, Q, dtype=torch.long),
              torch.zeros(1, 1, Q, C + Q), torch.zeros(1, 1, 1, Fr)]
        ex += [torch.zeros(1, XH, Fr, D) for _ in range(2 * L)]
        ex += [torch.zeros(1, H, C, D) for _ in range(2 * L)]
        with torch.no_grad():
            td = torch.jit.trace(dec, tuple(ex))
        ins = [ct.TensorType("input_ids", shape=(1, Q), dtype=np.int32),
               ct.TensorType("position_ids", shape=(1, Q), dtype=np.int32),
               ct.TensorType("self_mask", shape=(1, 1, Q, C + Q), dtype=np.float16),
               ct.TensorType("cross_mask", shape=(1, 1, 1, Fr), dtype=np.float16)]
        ins += [ct.TensorType(f"cross_{c}_{i}", shape=(1, XH, Fr, D), dtype=np.float16) for i in range(L) for c in "kv"]
        ins += [ct.TensorType(f"{c}_cache_{i}", shape=(1, H, C, D), dtype=np.float16) for i in range(L) for c in "kv"]
        outs = [ct.TensorType("token", dtype=np.int32)]
        outs += [ct.TensorType(f"new_{c}_{i}", dtype=np.float16) for i in range(L) for c in "kv"]
        dml = ct.convert(td, inputs=ins, outputs=outs, convert_to="mlprogram", minimum_deployment_target=target,
                         compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
        dml.save(str(out / f"decoder_q{Q}_c{C}_f{Fr}.mlpackage"))
        print(f"decoder q{Q} exported")


def run_coreml(args, mel, flen, prompt, ours, L, H, D, eos, Fr, valid, proc):
    import coremltools as ct
    units = {"ane": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY}[args.units]
    out = Path(args.out)
    t0 = time.time()
    enc = ct.models.MLModel(str(out / f"encoder_{args.frames}.mlpackage"), compute_units=units)
    dq = ct.models.MLModel(str(out / f"decoder_q{args.q}_c{args.cache}_f{Fr}.mlpackage"), compute_units=units)
    d1 = ct.models.MLModel(str(out / f"decoder_q1_c{args.cache}_f{Fr}.mlpackage"), compute_units=units)
    print(f"coreml load {time.time() - t0:.1f}s")
    feeds = {"input_features": mel.numpy(), "feature_length": flen.numpy()}
    enc.predict(feeds)
    ts = []
    for _ in range(5):
        t = time.perf_counter(); eo = enc.predict(feeds); ts.append(time.perf_counter() - t)
    print(f"encoder {np.median(ts) * 1000:.1f} ms")
    cross = []
    for i in range(L):
        cross += [eo[f"cross_k_{i}"].astype(np.float16), eo[f"cross_v_{i}"].astype(np.float16)]
    times = {"q": [], "q1": []}

    def call(name, f):
        m = d1 if name == "q1" else dq
        t = time.perf_counter()
        r = m.predict(f)
        times["q1" if name == "q1" else "q"].append(time.perf_counter() - t)
        return r

    run = Runner(call, L, H, D, args.cache, args.q, eos, Fr)
    toks = run.decode(cross, valid, prompt, [], 150)
    print("coreml   :", proc.tokenizer.decode(toks, skip_special_tokens=True))
    same = sum(a == b for a, b in zip(toks, ours))
    print(f"coreml vs torch: {same}/{max(len(toks), len(ours))} tokens equal")
    for k in times: times[k].clear()
    run2 = Runner(call, L, H, D, args.cache, args.q, eos, Fr)
    t = time.perf_counter()
    again = run2.decode(cross, valid, prompt, toks[:-3] + [5, 6, 7], 150)
    wall = time.perf_counter() - t
    print(f"refresh with guesses: equal={again == toks} calls={run2.calls} decode wall={wall * 1000:.0f} ms "
          f"q{args.q} median={np.median(times['q']) * 1000:.1f} ms q1 median={np.median(times['q1']) * 1000:.1f} ms")
    for k in times: times[k].clear()
    run3 = Runner(call, L, H, D, args.cache, args.q, eos, Fr)
    t = time.perf_counter()
    run3.decode(cross, valid, prompt, [], 150)
    print(f"refresh without guesses: {(time.perf_counter() - t) * 1000:.0f} ms, q1 median={np.median(times['q1']) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
