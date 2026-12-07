import torch

from transformer_lens.ActivationCache import ActivationCache


class UnprintableTensor(torch.Tensor):
    def __repr__(self):
        raise AssertionError("Cache representation should not format tensor values")


def test_repr_empty_cache():
    cache = ActivationCache({}, model=None)

    assert repr(cache) == "ActivationCache with keys []"
    assert str(cache) == repr(cache)


def test_repr_lists_all_keys_in_insertion_order_without_formatting_values():
    tensor = torch.tensor([1.0, 2.0]).as_subclass(UnprintableTensor)
    cache = ActivationCache({"blocks.1.hook_z": tensor, "hook_embed": tensor}, model=None)

    assert repr(cache) == "ActivationCache with keys ['blocks.1.hook_z', 'hook_embed']"
