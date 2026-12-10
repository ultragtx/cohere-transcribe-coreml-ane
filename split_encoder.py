"""Export a Cohere Transcribe 2 encoder in N parts (layer ranges), each small enough for the ANE.

part 0: features -> subsampler -> layers; middle parts: hidden -> layers; last part: -> cross K/V.
Every part takes feature_length and rebuilds its masks and rotary tables.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
import coremltools as ct
import cohere_coreml as C


@torch.no_grad()
def scale_residual(model, k):
    """Scale the encoder's residual stream by k (exact: every branch reads it through a scale-free
    RMSNorm, and the final norm is scale-free too), keeping fp16 activations far from overflow."""
    enc = model.model.encoder
    enc.subsampler.linear.weight.mul_(k); enc.subsampler.linear.bias.mul_(k)
    for l in enc.layers:
        for ff in (l.feed_forward1, l.feed_forward2):
            ff.up_proj.weight.mul_(k)
            if ff.up_proj.bias is not None: ff.up_proj.bias.mul_(k)
            if ff.down_proj.bias is not None: ff.down_proj.bias.mul_(k)
        o = l.self_attn.o_proj
        o.weight.mul_(k)
        if o.bias is not None: o.bias.mul_(k)
        pw = l.conv.pointwise_conv2
        pw.weight.mul_(k)
        if pw.bias is not None: pw.bias.mul_(k)


class EncPart(nn.Module):
    def __init__(self, model, lo, hi, first, last, frames):
        super().__init__()
        cos, sin = C.rope_tables(model.model.encoder.rotary_emb, C.enc_frames(frames))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.enc = model.model.encoder
        self.layers = nn.ModuleList(self.enc.layers[lo:hi])
        self.first, self.last = first, last
        self.proj = model.model.multi_modal_projector
        self.dec_layers = model.model.decoder.layers

    def forward(self, x, feature_length, T: int = 0):
        if self.first:
            mask = (torch.arange(x.shape[1])[None, :] < feature_length[:, None]).float()
            h = self.enc.subsampler(x, mask)
        else:
            h = x
        Fr = h.shape[1]
        out_len = self.enc._get_subsampling_output_length(feature_length)
        valid = torch.arange(Fr)[None, :] < out_len[:, None]
        attn = (1.0 - valid.float())[:, None, None, :] * C.NEG
        conv_mask = valid[:, None, None, :]
        pe = (self.cos, self.sin)
        for layer in self.layers:
            h = layer(h, attention_mask=attn, conv_mask=conv_mask, position_embeddings=pe)
        if not self.last:
            return h
        h = self.proj(self.enc.out_norm(h))
        outs = []
        for layer in self.dec_layers:
            a = layer.encoder_attn
            k = a.k_norm(a.k_proj(h).unflatten(-1, (a.k_proj.out_features // a.head_dim, a.head_dim))).transpose(1, 2)
            v = a.v_proj(h).unflatten(-1, (a.v_proj.out_features // a.head_dim, a.head_dim)).transpose(1, 2)
            outs += [k, v]
        return tuple(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--parts", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res-scale", type=float, default=0.125)
    args = ap.parse_args()
    model, proc = C.load(args.model_dir)
    import soundfile as sf
    audio, _ = sf.read(args.wav, dtype="float32")
    mel, n = C.features(proc, audio[:10 * 16000], args.frames)
    flen = torch.tensor([n], dtype=torch.int32)
    L = len(model.model.encoder.layers)
    cuts = [round(i * L / args.parts) for i in range(args.parts + 1)]
    parts = [EncPart(model, cuts[i], cuts[i + 1], i == 0, i == args.parts - 1, args.frames).eval() for i in range(args.parts)]
    # The parts chained in torch, residual scaled, must match the whole unscaled encoder.
    with torch.no_grad():
        whole = C.EncoderXK(model, args.frames).eval()(mel, flen)
    scale_residual(model, args.res_scale)
    with torch.no_grad():
        x = mel
        for p in parts:
            x = p(x, flen)
    print("split == whole:", all(torch.allclose(a, b, atol=2e-3, rtol=1e-3) for a, b in zip(whole, x)),
          max((a - b).abs().max().item() for a, b in zip(whole, x)))
    os.makedirs(args.out, exist_ok=True)
    nL = len(model.model.decoder.layers)
    hid = model.model.encoder.config.hidden_size
    x = mel
    for i, p in enumerate(parts):
        t0 = time.time()
        with torch.no_grad():
            tr = torch.jit.trace(p, (x, flen))
            nxt = p(x, flen)
        shape = tuple(x.shape)
        ins = [ct.TensorType("input_features" if i == 0 else "hidden", shape=shape,
                             dtype=np.float32 if i == 0 else np.float16),
               ct.TensorType("feature_length", shape=(1,), dtype=np.int32)]
        outs = ([ct.TensorType(f"cross_{c}_{j}", dtype=np.float16) for j in range(nL) for c in "kv"]
                if i == len(parts) - 1 else [ct.TensorType("hidden_out", dtype=np.float16)])
        m = ct.convert(tr, inputs=ins, outputs=outs, convert_to="mlprogram",
                       minimum_deployment_target=getattr(ct.target, os.environ.get("CT_TARGET", "macOS14")),
                       compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
        m.save(f"{args.out}/encoder_{args.frames}_p{i}of{args.parts}.mlpackage")
        print(f"part {i} layers {cuts[i]}-{cuts[i + 1]} exported in {time.time() - t0:.0f}s", flush=True)
        x = nxt


if __name__ == "__main__":
    main()
