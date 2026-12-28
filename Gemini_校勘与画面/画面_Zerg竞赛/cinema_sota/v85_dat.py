"""Reuse the geometry-only shifted-window masks in Spandrel's DAT inference."""

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from functools import partial
from inspect import signature


@contextmanager
def dat_mask_cache(descriptor):
    """Share up to four recently used mask pairs during this DAT pass only.

    Spandrel DAT builds two constant masks on CPU for each shifted window
    block whenever the input differs from the training resolution. Its
    forward then calls mask.to(x.device) and only reads the result. Keep
    the original mask generator and dtype, but do the transfer just once.
    No image data, predictions, model weights or attention scores are cached.
    """
    stats = {"builds": 0, "hits": 0}
    masks = OrderedDict()

    def cached(block, original, H, W, dtype=None):
        device = block.attn_mask_0.device
        geometry = (type(block), tuple(block.split_size), tuple(block.shift_size),
                    H, W, dtype, device)
        if geometry in masks:
            masks.move_to_end(geometry)
            stats["hits"] += 1
        else:
            if len(masks) == 4:
                masks.popitem(last=False)
            masks[geometry] = tuple(m.to(device) for m in original(H, W, dtype=dtype))
            stats["builds"] += 1
        return masks[geometry]

    # Limit the override to this model instance, not the imported class.
    # Different Spandrel layouts and non-DAT models keep their normal path.
    model = getattr(descriptor, "model", None)
    with ExitStack() as cleanup:
        if model is not None and not model.training:
            for block in model.modules():
                if (type(block).__name__ != "Adaptive_Spatial_Attention"
                        or not type(block).__module__.startswith("spandrel.architectures.DAT.")
                        or getattr(block, "attn_mask_0", None) is None
                        or "calculate_mask" in vars(block)
                        or not callable(getattr(block, "calculate_mask", None))
                        or not hasattr(block, "split_size") or not hasattr(block, "shift_size")):
                    continue
                if tuple(signature(block.calculate_mask).parameters) != ("H", "W", "dtype"):
                    continue
                block.calculate_mask = partial(cached, block, block.calculate_mask)
                cleanup.callback(delattr, block, "calculate_mask")
        try:
            yield stats
        finally:
            masks.clear()
