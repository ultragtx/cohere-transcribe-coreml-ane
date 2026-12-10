"""Where a Core ML package runs: ops by preferred device (compute plan), then median predict time on
CPU+ANE vs CPU only. The plan is the compiler's preference; a package the Neural Engine cannot load at run
time falls back silently, so only the timing shows it (CPU+ANE no faster than CPU only).

usage: check_ane.py <package.mlpackage> [...]
       check_ane.py --chain <part0.mlpackage> <part1.mlpackage> ...   (all loaded at once, run in order)
"""
import collections, sys, time
import numpy as np
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

DTYPES = {65552: np.float16, 65568: np.float32, 131104: np.int32}


def plan(path):
    m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    p = MLComputePlan.load_from_path(path=m.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
    c = collections.Counter()
    for fn in p.model_structure.program.functions.values():
        for op in fn.block.operations:
            u = p.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None:
                c[type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")] += 1
    return dict(c)


def median_ms(path, units):
    m = ct.models.MLModel(path, compute_units=units)
    feeds = {}
    for i in m.get_spec().description.input:
        t = i.type.multiArrayType
        feeds[i.name] = (np.random.randn(*t.shape) * 0.5).astype(DTYPES[t.dataType])
    if "feature_length" in feeds:
        feeds["feature_length"][:] = feeds["input_features"].shape[1] * 5 // 6 if "input_features" in feeds else 1000
    for _ in range(2):
        m.predict(feeds)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        m.predict(feeds)
        ts.append(time.perf_counter() - t0)
    return np.median(ts) * 1000


def chain_ms(paths, units):
    """Median time of an encoder split into parts, every part loaded at once (the Neural Engine's
    resident budget is shared): part 0 takes input_features, the rest take the previous hidden_out."""
    ms = [ct.models.MLModel(p, compute_units=units) for p in paths]
    t = ms[0].get_spec().description.input[0].type.multiArrayType
    feats = {"input_features": (np.random.randn(*t.shape) * 0.5).astype(np.float32),
             "feature_length": np.array([t.shape[1] * 5 // 6], np.int32)}

    def run():
        o = ms[0].predict(feats)
        for m in ms[1:]:
            o = m.predict({"hidden": o["hidden_out"], "feature_length": feats["feature_length"]})

    for _ in range(2):
        run()
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        run()
        ts.append(time.perf_counter() - t0)
    return np.median(ts) * 1000


if sys.argv[1] == "--chain":
    paths = sys.argv[2:]
    ane, cpu = chain_ms(paths, ct.ComputeUnit.CPU_AND_NE), chain_ms(paths, ct.ComputeUnit.CPU_ONLY)
    print(f"chain of {len(paths)} ({paths[0]} ...): CPU+ANE {ane:.1f} ms  CPU only {cpu:.1f} ms", flush=True)
else:
    for path in sys.argv[1:]:
        ane, cpu = median_ms(path, ct.ComputeUnit.CPU_AND_NE), median_ms(path, ct.ComputeUnit.CPU_ONLY)
        print(f"{path}: plan {plan(path)}  CPU+ANE {ane:.1f} ms  CPU only {cpu:.1f} ms", flush=True)
