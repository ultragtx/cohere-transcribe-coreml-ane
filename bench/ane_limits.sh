#!/bin/zsh
# Which Cohere Transcribe 2 Core ML packages run on this Mac's Neural Engine, and how fast.
# Writes bench/results-<chip>.md. Takes about an hour, ~30 GB of disk and ~12 GB of RAM at peak.
set -eu
cd ${0:A:h}/..
CHIP=$(sysctl -n machdep.cpu.brand_string)
OUT=bench/results-${CHIP// /-}.md
P=.venv/bin/python
B=build
[ -x $P ] || { uv venv -q -p 3.12 && VIRTUAL_ENV=$PWD/.venv uv pip install -q -r requirements.txt; }
mkdir -p models data $B
[ -d models/nano ] || .venv/bin/hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/nano
[ -d models/2b ] || .venv/bin/hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/2b
# Test audio: an AISHELL-4 meeting (public, Chinese).
if [ ! -f data/clip.wav ]; then
  curl -sfL -o data/clip.flac https://huggingface.co/datasets/zhaochenyang20/AISHELL4/resolve/main/validation/audio/val_000000.flac
  afconvert -f WAVE -d LEI16@16000 -c 1 data/clip.flac data/clip.wav
fi
export CT_TARGET=macOS15  # block-wise int4 needs macOS 15 programs
step() { print -P "%F{cyan}== $*%f" >&2; }

step "Nano: export, int8, check against transformers"
[ -d $B/nano ] || $P cohere_coreml.py --model-dir models/nano --wav data/clip.wav --start 300 --secs 10 --export --out $B/nano
[ -d $B/nano_q8c ] || $P quantize.py $B/nano $B/nano_q8c q8c
NANO_CHECK=$($P cohere_coreml.py --model-dir models/nano --wav data/clip.wav --start 300 --secs 10 --coreml --out $B/nano_q8c 2>&1 | grep -E "tokens equal|coreml vs torch|^encoder|refresh" || true)

step "2B: decoders, encoder in 6 / 3 / 1 parts"
[ -d $B/2b ] || $P cohere_coreml.py --model-dir models/2b --wav data/clip.wav --start 300 --secs 10 --export --out $B/2b
rm -rf $B/2b/encoder_1200.mlpackage  # unscaled whole encoder; split_encoder.py --parts 1 makes the scaled one
for n in 6 3 1; do [ -d $B/2b_s$n ] || $P split_encoder.py --model-dir models/2b --wav data/clip.wav --parts $n --out $B/2b_s$n; done

step "Quantize"
q() { [ -d $2 ] || $P quantize.py $1 $2 $3 ${4:-}; }
q $B/2b $B/2b_dec_q8c q8c decoder
q $B/2b $B/2b_dec_q4b32 q4b32 decoder
q $B/2b_s6 $B/2b_s6_q8c q8c
q $B/2b_s6 $B/2b_s6_q4b32 q4b32 p1of6
q $B/2b_s6 $B/2b_s6_p4g16 p4g16 p1of6
q $B/2b_s3 $B/2b_s3_q8c q8c
q $B/2b_s1 $B/2b_s1_q8c q8c
q $B/2b_s1 $B/2b_s1_p4g16 p4g16

step "Check each package on the Neural Engine"
CHECK=$($P check_ane.py \
  $B/nano/encoder_1200.mlpackage $B/nano_q8c/decoder_q16_c128_f150.mlpackage $B/nano_q8c/decoder_q1_c128_f150.mlpackage \
  $B/2b_s6/encoder_1200_p1of6.mlpackage $B/2b_s6_q8c/encoder_1200_p1of6.mlpackage \
  $B/2b_s6_q4b32/encoder_1200_p1of6.mlpackage $B/2b_s6_p4g16/encoder_1200_p1of6.mlpackage \
  $B/2b_s3/encoder_1200_p1of3.mlpackage $B/2b_s3_q8c/encoder_1200_p1of3.mlpackage \
  $B/2b_s1_q8c/encoder_1200_p0of1.mlpackage $B/2b_s1_p4g16/encoder_1200_p0of1.mlpackage \
  $B/2b_dec_q8c/decoder_q16_c128_f150.mlpackage $B/2b_dec_q8c/decoder_q1_c128_f150.mlpackage \
  $B/2b_dec_q4b32/decoder_q16_c128_f150.mlpackage $B/2b_dec_q4b32/decoder_q1_c128_f150.mlpackage 2>&1 | grep "plan" | sed "s|$B/||" || true)
step "All six 2B parts resident at once"
CHAIN=$( { $P check_ane.py --chain $B/2b_s6_q8c/encoder_1200_p{0..5}of6.mlpackage; $P check_ane.py --chain $B/2b_s6/encoder_1200_p{0..5}of6.mlpackage; } 2>&1 | grep "chain" | sed "s|$B/||" || true)

{
  echo "## $CHIP, macOS $(sw_vers -productVersion), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  echo; echo '```'; echo "$CHECK"; echo; echo "$CHAIN"; echo; echo "Nano int8 vs transformers:"; echo "$NANO_CHECK"; echo '```'
  echo; echo "Package sizes:"; echo '```'
  du -sh $B/2b_s6/encoder_1200_p1of6.mlpackage $B/2b_s6_q8c/encoder_1200_p1of6.mlpackage $B/2b_s6_q4b32/encoder_1200_p1of6.mlpackage \
    $B/2b_s6_p4g16/encoder_1200_p1of6.mlpackage $B/2b_s3/encoder_1200_p1of3.mlpackage $B/2b_s3_q8c/encoder_1200_p1of3.mlpackage \
    $B/2b_s1_q8c/encoder_1200_p0of1.mlpackage $B/2b_s1_p4g16/encoder_1200_p0of1.mlpackage | sed "s|$B/||"
  echo '```'
} > $OUT
step "Done: $OUT"
cat $OUT
