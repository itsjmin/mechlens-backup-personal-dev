#!/usr/bin/env python3
"""Benchmark the actual ActivationCache class in this source tree.

Use --stub-dependencies for a repr-only probe when TransformerLens and PyTorch
aren't installed. That mode loads the complete, unmodified source module with
import stubs and uses NumPy arrays instead of tensors.
"""

import argparse
import gc
import importlib.util
from pathlib import Path
import statistics
import sys
import time
import types


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "transformer_lens" / "ActivationCache.py"


def load_class(stub_dependencies):
    if not stub_dependencies:
        sys.path.insert(0, str(ROOT))
        from transformer_lens.ActivationCache import ActivationCache
        import torch
        return ActivationCache, lambda size: torch.zeros(size, dtype=torch.uint8), "PyTorch tensor"

    import numpy as np

    # Only imports are stubbed: execute the full original module and instantiate
    # its actual class, including its real constructor and representation.
    for name in ("einops", "torch", "jaxtyping", "transformer_lens", "transformer_lens.utilities"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["transformer_lens"].__path__ = [str(ROOT / "transformer_lens")]
    sys.modules["transformer_lens"].utilities = sys.modules["transformer_lens.utilities"]
    sys.modules["jaxtyping"].Float = object
    sys.modules["jaxtyping"].Int = object
    utils = sys.modules["transformer_lens.utilities"]
    utils.Slice = object
    utils.SliceInput = object
    utils.warn_if_mps = lambda *args: None
    spec = importlib.util.spec_from_file_location("activation_cache_probe_source", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ActivationCache, lambda size: np.zeros(size, dtype=np.uint8), "NumPy array (stub mode)"


def measure(cache_class, make_payload, count, payload_bytes, key_padding, repeats=9):
    payload = make_payload(payload_bytes)
    cache = cache_class(
        {f"blocks.{i}.hook_" + "x" * key_padding: payload for i in range(count)},
        model=None,
    )
    result = repr(cache)
    gc.collect()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = repr(cache)
        samples.append(time.perf_counter_ns() - start)
    print(f"{count:>7} {payload_bytes:>13} {key_padding:>11} {len(result):>13} {statistics.median(samples) / 1e6:>12.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stub-dependencies", action="store_true", help="Load the real class with import stubs and NumPy values")
    args = parser.parse_args()
    cache_class, make_payload, payload_type = load_class(args.stub_dependencies)
    print(f"Class: {cache_class.__module__}.{cache_class.__qualname__} from {SOURCE}")
    print(f"Values: {payload_type}; one shared value per case. Median of 9 repr calls.")
    print(f"{'keys':>7} {'payload_bytes':>13} {'key_padding':>11} {'output_chars':>13} {'median_ms':>12}")
    for case in [
        (1, 0, 8), (100, 0, 8), (1_000, 0, 8), (10_000, 0, 8),
        (100_000, 0, 8), (1_000, 1_000_000, 8),
        (1_000, 20_000_000, 8), (1_000, 0, 128),
    ]:
        measure(cache_class, make_payload, *case)


if __name__ == "__main__":
    main()
