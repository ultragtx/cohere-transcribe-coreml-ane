# Accuracy (M1 Max, macOS 27)

Error rates in %: WER for English, CER for Chinese and Japanese. Lower is better. Both sides are normalised (`eval/score.py`): NFKC, lower case, simplified Chinese, numerals to digits, punctuation and spaces dropped; English goes through Whisper's normaliser.

Data (`eval/prep.py`, public sets only):

- **short**: FLEURS test, 150 utterances each of zh, en and ja (seed 0). 174 are at most 10 s long, 276 are longer.
- **long**: one stream per language joined from 40 of those utterances with 0.8–1.6 s pauses (stream_zh 509 s, stream_en 460 s, stream_ja 570 s), and two 5 min excerpts of AISHELL-4 meetings (validation 0 and 1, from 300 s, scored together).

Systems:

- **torch**: transformers, fp32, greedy decoding, whole clip at once.
- **MLX**: Qwen3-ASR 1.7B on the GPU through MLX, whole clip at once.
- **ANE**: `cohere-ane file` with the int8 packages. Audio is cut into sentences of at most 12 s at pauses, each one recognised on its own.
- **ANE live**: `cohere-ane serve`, audio sent at real time in 100 ms chunks, refreshed once a second. The text is the sentences the runtime committed (`piece` events).

## Short clips

| System | en | ja | zh |
|---|---|---|---|
| Qwen3-ASR 1.7B, MLX | 2.77 | 5.68 | 6.70 |
| Qwen3-ASR 1.7B, torch | 2.86 | 5.67 | 6.70 |
| Qwen3-ASR 1.7B, ANE | 4.17 | 8.18 | 7.88 |
| Qwen3-ASR 0.6B, torch | 4.48 | 9.86 | 7.18 |
| Qwen3-ASR 0.6B, ANE | 5.70 | 11.02 | 7.97 |
| Cohere 2B, torch | 2.83 | 2.45 | 7.58 |
| Cohere 2B, ANE | 3.35 | 3.46 | 8.01 |
| Cohere Nano, ANE | 4.75 | 5.30 | 10.43 |

Split at 10 s, the length up to which the ANE runtime recognises a clip in one piece:

| System | ≤10 s: en | ja | zh | >10 s: en | ja | zh |
|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, torch | 2.51 | 7.53 | 5.29 | 3.21 | 5.43 | 7.25 |
| Qwen3-ASR 1.7B, ANE | 2.51 | 6.98 | 5.48 | 5.81 | 8.34 | 8.82 |
| Qwen3-ASR 0.6B, torch | 4.29 | 10.96 | 5.61 | 4.66 | 9.72 | 7.80 |
| Qwen3-ASR 0.6B, ANE | 3.43 | 9.63 | 5.48 | 7.93 | 11.20 | 8.94 |
| Cohere 2B, torch | 2.27 | 1.55 | 5.99 | 3.39 | 2.57 | 8.20 |
| Cohere 2B, ANE | 2.21 | 1.55 | 6.25 | 4.48 | 3.71 | 8.69 |
| Cohere Nano, ANE | 3.43 | 4.54 | 7.65 | 6.06 | 5.40 | 11.51 |

- **Up to 10 s the int8 ANE exports match fp32 torch.** The differences go both ways and are within noise.
- **Longer clips lose to the cut into sentences.** Each sentence is recognised without the text before it. Qwen3-ASR loses more from this (1.6–2.9 points) than Cohere 2B (0.5–1.1).

## Long recordings

| System | AISHELL-4 | stream_en | stream_ja | stream_zh |
|---|---|---|---|---|
| Qwen3-ASR 1.7B, MLX | 10.74 | 4.77 | 6.82 | 7.77 |
| Qwen3-ASR 1.7B, ANE | 12.76 | 4.77 | 9.59 | 7.96 |
| Qwen3-ASR 0.6B, ANE | 14.34 | 5.21 | 13.33 | 8.66 |
| Cohere 2B, ANE | 15.92 | 4.66 | 3.79 | 8.28 |
| Cohere Nano, ANE | 21.02 | 4.99 | 6.00 | 10.06 |
| Qwen3-ASR 1.7B, ANE live | 13.98 | 4.99 | 9.85 | 8.79 |
| Qwen3-ASR 0.6B, ANE live | 15.56 | 6.29 | 11.49 | 8.85 |
| Cohere 2B, ANE live | 17.00 | 4.88 | 5.28 | 8.79 |
| Cohere Nano, ANE live | 22.91 | 5.97 | 6.31 | 10.83 |

- **Live costs about one point** over recognising the same recording offline.
- **Meetings (AISHELL-4):** Qwen3-ASR 1.7B is the most accurate on the Neural Engine, 3 points ahead of Cohere 2B.
- **Japanese:** Cohere 2B is clearly ahead.
- **English and read Chinese:** the models are close.

## Live load

Neural Engine time per second of audio (duty), and the time of one refresh, in the live runs above:

| Model | Duty | Refresh p50 | Refresh p90 |
|---|---|---|---|
| Cohere Nano | 12–14% | 115–130 ms | 160–200 ms |
| Cohere 2B | 25–40% | 250–370 ms | 300–490 ms |
| Qwen3-ASR 0.6B | 31–41% | 330–380 ms | 470–580 ms |
| Qwen3-ASR 1.7B | 54–69% | 560–660 ms | 0.85–1.2 s |

Qwen3-ASR 1.7B keeps up with real time on an M1 Max, but with little headroom. Most of its time is the KV cache being copied in and out of the three decoder parts at each call. Power was not measured for Qwen3-ASR.
