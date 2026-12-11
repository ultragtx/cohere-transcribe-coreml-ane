# cohere-transcribe-coreml-ane

Core ML exports of [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Nano and 2B) that run on the Apple Neural Engine. They are shaped for realtime captions: the open sentence is re-recognised once a second, and each refresh checks the previous one's text instead of decoding it again.

**Exported packages** (Nano and 2B, int8): [huggingface.co/ultragtx/cohere-transcribe-coreml-ane](https://huggingface.co/ultragtx/cohere-transcribe-coreml-ane)

It also has an export of [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (0.6B and 1.7B) for the Neural Engine (`qwen/`), and a Swift runtime (`runtime/`) that serves either model's live captions to a host app.

**Status: work in progress.** Everything below was measured on an M1 Max with macOS 27, unless it says otherwise. Neural Engine limits differ between chips: see [bench/results-Apple-M4-Pro.md](bench/results-Apple-M4-Pro.md) for an M4 Pro ([#1](https://github.com/ultragtx/cohere-transcribe-coreml-ane/issues/1)).

**Accuracy** on FLEURS and AISHELL-4, offline and live, against transformers and MLX: [bench/accuracy.md](bench/accuracy.md). Up to 10 s, the int8 exports match fp32 transformers.

## What is different from other conversions

- **The 2B encoder runs on the Neural Engine.** Earlier community conversions of the 2B model run its encoder on the CPU or GPU, because a single program that large does not fit. Here it is exported in six parts of 8 layers each, called one after another. Each part is about 320 MB at int8 and fits.
- **Short windows.** The encoder takes 4, 8 or 12 s of audio instead of 35 s. A live sentence is cut at 10 s, so a refresh pays for the audio it has, not for a full window.
- **Cross-attention K/V come out of the encoder.** They are projected once per refresh, not at every decoder step.
- **A 16-token decoder.** It feeds the prompt and verifies the previous refresh's tokens 16 at a time, keeping them while the greedy prediction agrees. A 1-token decoder then continues from the first disagreement. The output equals plain greedy decoding.
- **External KV cache.** Each decoder call returns its positions' new K/V, and the host writes them into a 128-slot cache.

## fp16 on the Neural Engine

The Neural Engine computes in fp16. Five changes keep the export exact in maths and within fp16 range:

| Problem | Fix |
|---|---|
| RMSNorm's sum of squares overflows fp16. The 2B encoder's residual reaches about 6.6e3, whose square is far above 65504. | Divide each row by its max magnitude before squaring. `x / rms(x)` is unchanged. |
| `pow(x, 2)` in fp16 is wrong on some Neural Engines (FluidAudio #1242). | Use `x * x`. |
| RoPE angles traced in fp16 lose about n/2048 rad of resolution (Earshot keeps its rotary subgraph in fp32 for the same reason). | cos/sin tables are computed in fp32 and stored as constants. The decoder looks them up by position. |
| In the 2B encoder, one frame overflowed to `inf` under int8 weights. | The encoder's residual stream is scaled by 1/8, applied to the subsampler output, FFN `up_proj`, attention `o_proj` and conv `pointwise_conv2`. Every branch reads the stream through a scale-free RMSNorm, so the output is unchanged; with a power of two it is bit-identical in fp32. |
| `repeat_interleave` (GQA) and runtime-size reshapes do not convert. | KV heads are tiled with `cat`, and the `q_proj` rows and `o_proj` columns are permuted to match. All reshapes are static `unflatten`/`flatten`. |

## Neural Engine limits (M1 Max, measured)

One package loaded at a time. For an encoder-sized package, `CPU+ANE` no faster than `CPU only` means it fell back off the Neural Engine. Core ML does this silently, and the compute plan may still report the Neural Engine. Small decoders can run about as fast on the CPU as on the Neural Engine, so for them the timing does not tell.

| Package | Size | CPU+ANE | CPU only | On the Neural Engine |
|---|---|---|---|---|
| Nano encoder, 12 s, fp16 | 701 MB | 26 ms | | yes |
| 2B encoder, 1 of 6 parts, int8 | 314 MB | 18.7 ms | 51 ms | yes |
| 2B encoder, 1 of 3 parts, int8 | 628 MB | 45.9 ms | 108 ms | yes |
| 2B encoder, 1 of 3 parts, fp16 | 1.2 GB | 115 ms | 117 ms | no |
| 2B encoder, whole, int8 | 1.9 GB | 399 ms | 352 ms | no |
| 2B encoder, whole, 4-bit palette (grouped, 16) | 956 MB | 116 ms | 308 ms | yes |
| 2B encoder, 1 of 6 parts, int4 per block of 32 | 177 MB | 118 ms | 57 ms | no (slower than CPU) |

- **A single program** fits up to roughly 1 GB of compressed weights.
- **Across loaded programs**, six int8 parts (1.9 GB) stay resident. Six fp16 parts (3.7 GB) do not, and some of them fall back.
- **Block-wise int4**, which is MatMulNBits-style and is what Earshot's ONNX export uses, does not run natively on this Neural Engine. **Palettization** (a k-means lookup table, per grouped channel) does.
- **The encoder is compute-bound.** Each weight is used for 150 frames, so 4-bit is not faster than int8; it only halves memory. **The decoder is bandwidth-bound.** int8 cut a 16-token call from 11.4 to 5.8 ms on Nano.

## Speed (M1 Max, int8 weights)

| | Encoder (12 s window) | 16-token decoder call | 1-token decoder call |
|---|---|---|---|
| Nano | 26–28 ms | about 6 ms | about 5 ms |
| 2B (6 parts) | about 118 ms | 11–15 ms | 8–10 ms |

**Power.** Realtime Nano captions on an AISHELL-4 meeting, refreshed once a second and paced to real time, used 0.06 W on the Neural Engine. The GPU stayed at its idle level. 2B power has not been measured yet.

## Usage

```sh
uv venv -p 3.12 && uv pip install -r requirements.txt
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/nano

# Check the wrappers against transformers' greedy decode on a 10 s clip, then export (fp16):
python cohere_coreml.py --model-dir models/nano --wav clip.wav --lang en --export --out build_nano
# -> encoder_1200.mlpackage, decoder_q16_c128_f150.mlpackage, decoder_q1_c128_f150.mlpackage

# 2B: encoder in six parts (residual scaled by 1/8), decoders as above.
python split_encoder.py --model-dir models/2b --wav clip.wav --parts 6 --out build_2b_enc
python cohere_coreml.py --model-dir models/2b --wav clip.wav --export --out build_2b

# Weights: int8 per channel (recommended), or 4/6-bit palettes, or int4 per block (export with CT_TARGET=macOS15).
python quantize.py build_2b_enc build_2b_enc_q8 q8c

# Does it run on the Neural Engine?
python check_ane.py build_2b_enc_q8/*.mlpackage
python check_ane.py --chain build_2b_enc_q8/encoder_1200_p{0..5}of6.mlpackage   # all six parts loaded at once

# Measure this Mac's Neural Engine limits in one go; writes bench/results-<chip>.md:
zsh bench/ane_limits.sh
```

`cohere_coreml.py` also exports 4 s and 8 s encoders with `--frames 400` and `--frames 800`. A shorter encoder's K/V is padded to 150 frames on the host, and the cross mask hides the padding.

## Qwen3-ASR

`qwen/qwen_ane.py` holds the wrappers, with the same fp16 fixes as above, plus two more:

- **The 1.7B model has a super weight.** The input of layer 2's `down_proj` reaches about 1.5e4, and the projection overflows fp16. It is computed as `down_proj(x / 32) * 32`.
- **GQA without tiling.** The two query heads that share a KV head are stacked along the sequence, so the cache keeps 8 heads.

The pieces:

- **Encoder.** It takes one 8 s window (the model's own attention window) and returns 104 audio embeddings.
- **Decoder.** It is the Qwen3 language model with a 320-slot external KV cache and the greedy argmax inside. The 0.6B model has a 64-token decoder and a 1-token decoder. The 1.7B model's 64-token decoder is split into three parts (layers 0–10, 10–20 and 20–28), and it decodes single tokens too.
- **Host files.** The token embeddings (`embed.f16`), the mel filters and the vocabulary are kept on the host.

```sh
# The released checkpoint, converted to transformers' Qwen3ASRForConditionalGeneration:
python -m transformers.models.qwen3_asr.convert_qwen3_asr_to_hf --model_id Qwen/Qwen3-ASR-1.7B --dst_dir models/qwen17
python qwen/check_torch.py models/qwen17 eval/data zh_000 en_000      # wrappers vs transformers
python qwen/export.py models/qwen17 build_qwen17 320 64 0-10,10-20,20-28
python qwen/extras.py models/qwen17 build_qwen17                     # mel_filters.f32, vocab_bytes.json
python quantize.py build_qwen17 build_qwen17_q8 q8c                   # then copy the host files over
python qwen/check_coreml.py models/qwen17 build_qwen17_q8 eval/data zh_000 en_000
```

For the 0.6B model, leave out the parts: `export.py models/qwen06 build_qwen06 320 64`.

## Runtime

`runtime/` is a Swift command-line program, `cohere-ane`, for macOS 14 or later. It loads either model from a folder of compiled packages (`xcrun coremlcompiler compile <x>.mlpackage <folder>`) and picks Qwen3-ASR when the folder has `embed.f16`.

```sh
swift build -c release --package-path runtime
runtime/.build/release/cohere-ane serve models/ane/2b-int8                       # live captions over stdin/stdout
runtime/.build/release/cohere-ane file models/ane/qwen17-int8 eval/data/short.jsonl   # offline
```

- **Protocol.** The header of `main.swift` describes it.
- **Live text.** The open sentence is recognised again once a second of audio, and each refresh verifies the previous one's tokens. A sentence is committed at a 0.5 s pause, or cut at 10 s. Each commit comes out as a `piece` event with its start and end, so the host does not have to find sentence boundaries itself.
- **Silence.** A speech gate follows the noise floor, so quiet system audio is still heard.

## Evaluation

```sh
python eval/prep.py                                   # FLEURS + AISHELL-4 -> eval/data/*.jsonl
python eval/torch_ref.py models/2b eval/data/short.jsonl out/short_torch_2b.jsonl
python eval/qwen_ref.py models/qwen17 eval/data/short.jsonl out/short_qwen17_torch.jsonl
runtime/.build/release/cohere-ane file models/ane/2b-int8 eval/data/short.jsonl > out/short_ane_2b.jsonl
python eval/score.py eval/data/short.jsonl torch=out/short_torch_2b.jsonl ane=out/short_ane_2b.jsonl
```

`score.py` needs `cn2an`, `zhconv` and `whisper-normalizer`.

## Interfaces

- **`encoder_<T>`** (or the last part)
  - in: `input_features` [1, T, 128] fp32 (time-major log-mel from the model's feature extractor), `feature_length` [1] int32
  - out: `cross_k_i`, `cross_v_i` [1, 8, T/8, 128] fp16 per decoder layer
- **Middle encoder parts**
  - in: `hidden` and `feature_length`
  - out: `hidden_out`
- **`decoder_q<Q>_c128_f150`**
  - in: `input_ids` and `position_ids` [1, Q] int32; `self_mask` [1, 1, Q, 128+Q] (additive: cache slots, then the Q new positions causally); `cross_mask` [1, 1, 1, 150]; the cross K/V; `k_cache_i`, `v_cache_i` [1, 4, 128, 128]
  - out: `token` [1, Q] int32 (greedy); `new_k_i`, `new_v_i` [1, 4, Q, 128]
- **Prompt:** `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|lang|>`

## License

Code: Apache-2.0. The model weights are [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs and [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) by the Qwen team, both released under Apache-2.0. This project is not affiliated with Cohere or Qwen.
