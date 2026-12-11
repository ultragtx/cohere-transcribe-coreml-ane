"""Qwen3-ASR for the Neural Engine: an 8 s encoder window and a Q-token decoder with an
external KV cache, written with static shapes and fp16-safe norms; a torch reference
runner that uses them exactly as the Core ML runtime will."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK, WIN_CHUNKS, TOK_PER_CHUNK = 100, 8, 13
WIN_FRAMES, WIN_TOKENS = CHUNK * WIN_CHUNKS, TOK_PER_CHUNK * WIN_CHUNKS
NEG = -1e4
DOWN_SCALE = 32.0
EOS = 151645
PREFIX = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]   # <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>
SUFFIX_HEAD = [151670, 151645, 198, 151644, 77091, 198, 11528]       # <|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage
ASR_TEXT = 151704                                                     # <asr_text>


def norm_max(x):
    """x scaled by its row's max magnitude: a norm that divides by the row's scale is
    unchanged, and its sum of squares stays in fp16 range."""
    return x / x.abs().amax(-1, keepdim=True).clamp(min=1e-4)


def rms(x, w, eps):
    xs = norm_max(x)
    return w * (xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + eps))


def layer_norm(x, ln):
    xs = norm_max(x)
    mu = xs.mean(-1, keepdim=True)
    d = xs - mu
    return ln.weight * (d * torch.rsqrt((d * d).mean(-1, keepdim=True) + ln.eps)) + ln.bias


def post_cnn_tokens(frames):
    """Tokens a chunk of `frames` valid mel frames gives (three stride-2 convolutions)."""
    n = frames
    for _ in range(3):
        n = (n - 1) // 2 + 1 if n > 0 else 0
    return n


class EncWin(nn.Module):
    """One 8 s window: mel [1,128,800] -> audio embeddings [1,104,D]; tok_mask [1,1,1,104] is
    additive (0 for the tokens of valid frames). Attention stays within the window, as in the model."""

    def __init__(self, model):
        super().__init__()
        self.at = model.model.audio_tower
        self.proj = model.model.multi_modal_projector
        c = self.at.config
        self.heads, self.hd = c.encoder_attention_heads, c.d_model // c.encoder_attention_heads
        self.register_buffer('pos', self.at.positional_embedding.positional_embedding[:TOK_PER_CHUNK].clone().float())

    def forward(self, mel, tok_mask):
        at = self.at
        x = mel.unflatten(2, (WIN_CHUNKS, CHUNK)).permute(2, 0, 1, 3)            # [8,1,128,100]
        x = F.gelu(at.conv2d1(x))
        x = F.gelu(at.conv2d2(x))
        x = F.gelu(at.conv2d3(x))                                                  # [8,480,16,13]
        x = x.permute(0, 3, 1, 2).flatten(2)                                       # [8,13,7680]
        x = at.conv_out(x) + self.pos                                              # [8,13,D]
        h = x.flatten(0, 1).unsqueeze(0)                                           # [1,104,D]
        for l in at.layers:
            r = h
            y = layer_norm(h, l.self_attn_layer_norm)
            a = l.self_attn
            q = a.q_proj(y).unflatten(2, (self.heads, self.hd)).transpose(1, 2)
            k = a.k_proj(y).unflatten(2, (self.heads, self.hd)).transpose(1, 2)
            v = a.v_proj(y).unflatten(2, (self.heads, self.hd)).transpose(1, 2)
            s = (q * a.scaling) @ k.transpose(-1, -2) + tok_mask
            o = torch.softmax(s, -1) @ v
            h = r + a.out_proj(o.transpose(1, 2).flatten(2))
            r = h
            y = layer_norm(h, l.final_layer_norm)
            h = r + l.fc2(F.gelu(l.fc1(y)))
        h = layer_norm(h, self.at.ln_post)
        return self.proj(h)


def rope_table(theta, dim, n):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    ang = torch.arange(n, dtype=torch.float64)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().float(), emb.sin().float()


def rot_half(x):
    x1, x2 = x.chunk(2, -1)
    return torch.cat([-x2, x1], -1)


class DecQ(nn.Module):
    """Q tokens of the language model: hidden [1,Q,H] (token or audio embeddings) at
    position_ids [Q], self_mask [1,1,Q,C+Q] additive over the C cache slots then the Q new
    positions; k_cache_i / v_cache_i [1,KV,C,hd]. Out: token [1,Q] (greedy next token after
    each position) and new_k_i / new_v_i [1,KV,Q,hd]. The two query heads of a KV head are
    stacked along the length, so K and V are not repeated."""

    def __init__(self, model, Q, C, layers=None, head=True):
        super().__init__()
        lm = model.model.language_model
        c = lm.config
        self.Q, self.C = Q, C
        self.layers = lm.layers if layers is None else lm.layers[layers[0]:layers[1]]
        self.norm, self.head = lm.norm, head
        self.H, self.nh, self.kv, self.hd, self.eps = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        self.g = self.nh // self.kv
        cos, sin = rope_table(c.rope_parameters['rope_theta'], self.hd, C + Q)
        self.register_buffer('cos', cos)
        self.register_buffer('sin', sin)
        if head:
            w = model.lm_head.weight if hasattr(model, 'lm_head') else lm.embed_tokens.weight
            parts = 3
            n = math.ceil(w.shape[0] / parts)
            self.heads = nn.ModuleList()
            for i in range(parts):
                lin = nn.Linear(self.H, min(n, w.shape[0] - i * n), bias=False)
                lin.weight = nn.Parameter(w[i * n:(i + 1) * n].detach().clone())
                self.heads.append(lin)
            self.part = n

    def forward(self, hidden, position_ids, self_mask, *cache):
        Q, KV, g, hd = self.Q, self.kv, self.g, self.hd
        cos = self.cos[position_ids].unsqueeze(0).unsqueeze(0)                    # [1,1,Q,hd]
        sin = self.sin[position_ids].unsqueeze(0).unsqueeze(0)
        mask = torch.cat([self_mask] * g, 2)                                       # [1,1,gQ,C+Q]
        h = hidden
        new = []
        for i, l in enumerate(self.layers):
            a = l.self_attn
            r = h
            y = rms(h, l.input_layernorm.weight, self.eps)
            q = a.q_proj(y).unflatten(2, (KV, g, hd))                              # [1,Q,KV,g,hd]
            q = rms(q, a.q_norm.weight, self.eps)
            k = rms(a.k_proj(y).unflatten(2, (KV, hd)), a.k_norm.weight, self.eps).transpose(1, 2)  # [1,KV,Q,hd]
            v = a.v_proj(y).unflatten(2, (KV, hd)).transpose(1, 2)
            q = q.permute(0, 2, 3, 1, 4).flatten(2, 3)                             # [1,KV,gQ,hd]
            q = q * torch.cat([cos] * g, 2) + rot_half(q) * torch.cat([sin] * g, 2)
            k = k * cos + rot_half(k) * sin
            new += [k, v]
            K = torch.cat([cache[2 * i], k], 2)                                    # [1,KV,C+Q,hd]
            V = torch.cat([cache[2 * i + 1], v], 2)
            s = (q * a.scaling) @ K.transpose(-1, -2) + mask
            o = torch.softmax(s, -1) @ V                                           # [1,KV,gQ,hd]
            o = o.unflatten(2, (g, Q)).permute(0, 3, 1, 2, 4).flatten(2)          # [1,Q,nh*hd]
            h = r + a.o_proj(o)
            r = h
            y = rms(h, l.post_attention_layernorm.weight, self.eps)
            m = l.mlp
            # The input of a down_proj reaches ~15k (layer 2's super weight in 1.7B): scaled
            # down, its products do not overflow fp16 inside the matmul; exact (a power of two).
            h = r + m.down_proj(F.silu(m.gate_proj(y)) * m.up_proj(y) * (1 / DOWN_SCALE)) * DOWN_SCALE
        if not self.head:
            return (h, *new)
        y = rms(h, self.norm.weight, self.eps)
        best_v, best_i = None, None
        for i, lin in enumerate(self.heads):
            lg = lin(y)
            v, idx = lg.max(-1)
            idx = idx.to(torch.int32) + i * self.part
            if best_v is None:
                best_v, best_i = v, idx
            else:
                take = v > best_v
                best_v = torch.where(take, v, best_v)
                best_i = torch.where(take, idx, best_i)
        return (best_i, *new)


def lang_ids(tok, lang):
    name = {'zh': 'Chinese', 'en': 'English', 'ja': 'Japanese', 'ko': 'Korean', 'yue': 'Cantonese'}.get(lang, lang)
    return tok.encode(' ' + name)  # "language Chinese": the space belongs to the name's token


def features(proc, audio):
    """Log-mel [128, frames] padded to a multiple of 100, and the valid frame count."""
    fe = proc.feature_extractor(audio, sampling_rate=16000, return_tensors='pt', padding=False, return_attention_mask=True)
    return fe['input_features'][0], int(fe['attention_mask'][0].sum())


class Runner:
    """Greedy decoding through EncWin and DecQ (torch modules or Core ML callables), keeping
    the KV cache on the host as the Swift runtime does."""

    def __init__(self, enc, dq, d1, embed, n_layers, kv, hd, C, Q):
        self.enc, self.dq, self.d1, self.embed = enc, dq, d1, embed
        self.L, self.kv, self.hd, self.C, self.Q = n_layers, kv, hd, C, Q

    def audio_embeddings(self, mel, frames):
        out = []
        n_win = math.ceil(frames / WIN_FRAMES)
        for w in range(n_win):
            f0 = w * WIN_FRAMES
            m = torch.zeros(1, 128, WIN_FRAMES)
            seg = mel[:, f0:f0 + WIN_FRAMES]
            m[0, :, :seg.shape[1]] = seg
            valid = []
            for c in range(WIN_CHUNKS):
                fr = max(0, min(CHUNK, frames - f0 - c * CHUNK))
                valid += [t < post_cnn_tokens(fr) for t in range(TOK_PER_CHUNK)]
            vm = torch.tensor(valid)
            mask = torch.where(vm, 0.0, NEG).view(1, 1, 1, WIN_TOKENS)
            e = self.enc(m, mask)[0]
            out.append(e[vm])
        return torch.cat(out, 0)

    def decode(self, seq_embeds, n_prompt, guess=(), budget=200):
        """seq_embeds [N,H]: prompt embeddings; returns greedy tokens after the prompt."""
        C, Q = self.C, self.Q
        cache = [torch.zeros(1, self.kv, C, self.hd) for _ in range(2 * self.L)]
        n = 0

        def run(model, embs, q):
            nonlocal n
            hid = torch.zeros(1, q, embs.shape[-1])
            hid[0, :embs.shape[0]] = embs
            pos = torch.arange(n, n + q, dtype=torch.int32)
            W = C + q
            mask = torch.full((1, 1, q, W), NEG)
            mask[..., :n] = 0
            for r in range(q):
                mask[0, 0, r, C:C + r + 1] = 0
            return model(hid, pos, mask, *cache)

        def keep(outs, count):
            nonlocal n
            for i in range(2 * self.L):
                cache[i][:, :, n:n + count] = outs[1 + i][:, :, :count]
            n += count

        seq = list(seq_embeds)
        out, pos, nxt = [], 0, None
        while pos < len(seq):
            chunk = seq[pos:pos + Q]
            o = run(self.dq, torch.stack(chunk), Q)
            keep(o, len(chunk))
            nxt = int(o[0][0, len(chunk) - 1])
            pos += len(chunk)
        while nxt != EOS and len(out) < budget and n < C:
            out.append(nxt)
            o = run(self.d1, self.embed(torch.tensor([nxt])), 1)
            keep(o, 1)
            nxt = int(o[0][0, 0])
        return out
