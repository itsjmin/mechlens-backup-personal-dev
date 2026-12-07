# ActivationCache representation: issue #1126 triage

## Report and scope

The GitHub notification says: “Printing a large cache hangs the notebook. Could
repr be truncated?” Its subject describes the representation as very slow for
large caches. The notification contains no reproduction, timings, model or
cache dimensions, environment details, or traceback. It does not identify which
expression was displayed or establish where the time was spent.

This investigation used fork revision
`33387b7def1ead3a8cba532a729da5599e875873`.

## What the code does

`ActivationCache.__repr__` returns
`f"ActivationCache with keys {list(self.cache_dict.keys())}"`. Ordinary
`print(cache)` uses that representation through the default string conversion;
ordinary notebook plain-text display also uses it. The representation builds
a list of all keys and formats those strings. It does not format tensor values,
move tensors to the CPU, or invoke cache-analysis methods. Its output and work
scale with the number and length of keys. Custom notebook formatters may use a
different path.

Displaying `cache.cache_dict` or an individual cached tensor is a different
operation and can invoke tensor formatting. Cache creation also happens before
display: `HookedTransformer.run_with_cache` runs the model with caching hooks
and wraps the resulting dictionary. The default filter caches all hooks; each
save hook detaches the activation, moves it to the requested cache device,
applies a position slice, and stores it. Forward computation, retaining
activations, memory pressure, and cross-device transfers are possible sources
of latency, but this report does not identify any of them as the cause.

## Measurements

The probe at `debugging/activation_cache_repr_probe.py` was run without
`--stub-dependencies`, importing the actual class and using CPU PyTorch
`2.15.0+cpu` tensors. Each case uses one tensor shared by all entries. Times
below are medians of nine calls on one machine; they measure string creation,
not notebook rendering or cache construction.

| Keys | Shared tensor size | Extra characters per key | Output characters | Median `repr` time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 bytes | 8 | 52 | 0.0007 ms |
| 100 | 0 bytes | 8 | 2,716 | 0.0130 ms |
| 1,000 | 0 bytes | 8 | 27,916 | 0.0692 ms |
| 10,000 | 0 bytes | 8 | 288,916 | 0.8659 ms |
| 100,000 | 0 bytes | 8 | 2,988,916 | 11.3702 ms |
| 1,000 | 1 MB | 8 | 27,916 | 0.0704 ms |
| 1,000 | 20 MB | 8 | 27,916 | 0.0722 ms |
| 1,000 | 0 bytes | 128 | 147,916 | 0.2961 ms |

In this run, increasing key count or length increased output and formatting
time; increasing the shared tensor size at fixed keys did not. A large output
could still be expensive for a notebook frontend to render. The reported hang
has not been reproduced.

The tests in `tests/unit/test_activation_cache_repr.py` capture the current
empty representation, insertion order, and the fact that values are not
formatted. Running them alongside `tests/acceptance/test_activation_cache.py`
gave 44 passed, with two warnings.

## Reproduction to request

Ask for the exact notebook expression and a minimal reproducer, package and
notebook versions, device, model and input dimensions, cache key count, and
PyTorch print settings. Time model/cache creation, `repr(cache)`, and display
of the already-created string separately; synchronize the accelerator around
timed model operations when applicable. Compare displaying the wrapper with
displaying `cache.cache_dict` or a single tensor if that matches the original
expression. Record output length and memory use. This can distinguish cache
construction, Python formatting, tensor formatting, and frontend rendering
before deciding whether truncating the wrapper's keys would help.

## Draft reply

Thanks for the report! Could you share the exact notebook expression, a small
reproducer, your TransformerLens/PyTorch and notebook versions, device, and the
number of cache keys? On our fork, `repr(cache)` lists keys without formatting
the cached tensors. Timing cache creation, `repr(cache)`, and displaying the
resulting string separately would help us locate the hang and tell whether
truncating the key list would address it.
