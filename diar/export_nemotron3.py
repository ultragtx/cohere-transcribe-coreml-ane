"""Nemotron 3 Diarization (nvidia/Nemotron-3-Diarization) for the Neural Engine: one streaming step as a
static-shape Core ML program. The input is the step's encoder embeddings, the speaker cache, FIFO, chunk and
look-ahead frames (L at most, padded at the end), and a mask of the valid ones; the output is the speaker logits
at 10 ms. The host keeps the cache (transformers' Nemotron3DiarizationSpeakerCache), the embedder and the mel.

usage: export_nemotron3.py <out dir> [L=541]   (low latency: 264 cache + 264 FIFO + 9 chunk + 4 look-ahead)
Writes diar_step_l<L>.mlpackage, its compiled .mlmodelc, embedder.f32 and silence.f32: the files voxtnew-ane loads.
"""
import os, subprocess, sys
import numpy as np, torch, torch.nn as nn
import coremltools as ct
from transformers import AutoModelForAudioFrameClassification

MODEL = 'nvidia/Nemotron-3-Diarization'


class Step(nn.Module):
    """The encoder, projection, upsampler and classifier written out with static shapes."""

    def __init__(self, model, length):
        super().__init__()
        self.model, self.length = model, length
        tower = model.model.audio_tower
        cos, sin = tower.rotary_emb(torch.zeros(1, length, tower.config.hidden_size), torch.arange(length)[None])
        self.register_buffer('cos', cos[:, None])  # [1, 1, L, 64]
        self.register_buffer('sin', sin[:, None])
        self.heads = tower.config.num_attention_heads
        self.dim = tower.config.hidden_size // self.heads

    def rot(self, x):
        h = self.dim // 2
        return x * self.cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * self.sin

    def attn(self, a, x, add):
        L, H, D = self.length, self.heads, self.dim
        q = self.rot(a.q_proj(x).view(1, L, H, D).transpose(1, 2))
        k = self.rot(a.k_proj(x).view(1, L, H, D).transpose(1, 2))
        v = a.v_proj(x).view(1, L, H, D).transpose(1, 2)
        w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * a.scaling + add, dim=-1)
        return a.o_proj(torch.matmul(w, v).transpose(1, 2).reshape(1, L, H * D))

    def forward(self, embeds, mask):
        tower, L = self.model.model.audio_tower, self.length
        add = (1.0 - mask).view(1, 1, 1, L) * -1e4  # padding keys hidden; positions restart at every step
        h = tower.input_layer_norm(embeds)
        for layer in tower.layers:
            h = h + self.attn(layer.self_attn, layer.layer_norm1(h), add)
            m = layer.mlp
            h = h + m.fc2(m.activation_fn(m.fc1(layer.layer_norm2(h))))
        h = tower.layer_norm(h)
        h = self.model.model.proj(h) * mask.view(1, L, 1)  # the upsampler's convolution sees zeros past the input
        up = self.model.model.upsampler
        h = up.conv(h.transpose(1, 2)).transpose(1, 2).reshape(1, L * up.upsample_factor, -1)
        return self.model.classifier(h)


def load():
    return AutoModelForAudioFrameClassification.from_pretrained(MODEL, attn_implementation='eager').eval()


if __name__ == '__main__':
    out = sys.argv[1]
    length = int(sys.argv[2]) if len(sys.argv) > 2 else 541
    os.makedirs(out, exist_ok=True)
    model = load()
    step = Step(model, length).eval()
    ex = (torch.randn(1, length, 512) * 0.5, torch.ones(1, length))
    with torch.inference_mode():
        # the step against the model's own forward over the same unpadded input
        n = 300
        x = torch.randn(1, n, 512) * 0.5
        ref = model.classifier(model.model(inputs_embeds=x, position_ids=torch.arange(n)[None]).last_hidden_state)
        got = step(torch.cat([x, torch.zeros(1, length - n, 512)], 1), torch.cat([torch.ones(1, n), torch.zeros(1, length - n)], 1))
        print('torch step vs model: max |Δlogit|', float((got[:, :n * 8] - ref).abs().max()), flush=True)
        traced = torch.jit.trace(step, ex)
    m = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS14,
                   compute_precision=ct.precision.FLOAT16,
                   inputs=[ct.TensorType('embeds', shape=(1, length, 512), dtype=np.float32),
                           ct.TensorType('mask', shape=(1, length), dtype=np.float32)],
                   outputs=[ct.TensorType('logits', dtype=np.float32)])
    pkg = f'{out}/diar_step_l{length}.mlpackage'
    m.save(pkg)
    # What voxtnew-ane loads: the compiled step, and the host's share as raw float32: the embedder
    # (stacked 8 mel frames → 512) and the silence embedding.
    subprocess.run(['xcrun', 'coremlcompiler', 'compile', pkg, out], check=True)
    emb = model.model.audio_tower.embedder.projection.weight.detach().float().numpy()  # [512, 1024]
    emb.astype('<f4').tofile(f'{out}/embedder.f32')
    model.silence_embeds.detach().float().numpy().astype('<f4').tofile(f'{out}/silence.f32')
    print('saved', out, emb.shape, flush=True)
