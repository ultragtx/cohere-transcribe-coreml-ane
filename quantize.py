"""Weight quantization variants of exported fp16 packages.

usage: quant.py <src dir> <dst dir> <q8c|q8b32|q4b32|p4g16|p6g16|p4t> [name substring filter]
q8c: int8 per output channel; q8b32 / q4b32: int8 / int4 per block of 32 (macOS 15 programs only).
"""
import glob, os, sys
import coremltools as ct, coremltools.optimize.coreml as cto
src, dst, mode = sys.argv[1:4]
flt = sys.argv[4] if len(sys.argv) > 4 else ''
cfgs = {
    'q8c': cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel'),
    'q8b32': cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_block', block_size=32),
    'q4b32': cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int4', granularity='per_block', block_size=32),
}
pal = {
    'p4g16': cto.OpPalettizerConfig(mode='kmeans', nbits=4, granularity='per_grouped_channel', group_size=16),
    'p6g16': cto.OpPalettizerConfig(mode='kmeans', nbits=6, granularity='per_grouped_channel', group_size=16),
    'p4t': cto.OpPalettizerConfig(mode='kmeans', nbits=4, granularity='per_tensor'),
}
for p in sorted(glob.glob(f'{src}/*.mlpackage')):
    if flt not in os.path.basename(p):
        continue
    m = ct.models.MLModel(p, skip_model_load=True)
    if mode in pal:
        q = cto.palettize_weights(m, config=cto.OptimizationConfig(global_config=pal[mode]))
    else:
        q = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cfgs[mode]))
    os.makedirs(dst, exist_ok=True)
    q.save(f'{dst}/{os.path.basename(p)}')
    print(mode, os.path.basename(p), flush=True)
