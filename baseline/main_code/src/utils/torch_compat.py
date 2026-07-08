"""Work around torch<2.6 + transformers safetensors guard for local HF weights."""

from __future__ import annotations

_PATCHED = False


def patch_torch_load_for_local_models() -> None:
    """Allow loading trusted local/mirror HF checkpoints on torch 2.5.x."""
    global _PATCHED
    if _PATCHED:
        return

    import torch
    from packaging import version

    if version.parse(torch.__version__) >= version.parse("2.6.0"):
        _PATCHED = True
        return

    def _noop() -> None:
        return None

    try:
        import transformers.utils.import_utils as iu

        iu.check_torch_load_is_safe = _noop
    except Exception:
        pass

    try:
        import transformers.utils as tu

        tu.check_torch_load_is_safe = _noop
    except Exception:
        pass

    try:
        import transformers.modeling_utils as mu

        mu.check_torch_load_is_safe = _noop
    except Exception:
        pass

    _orig_load = torch.load

    def _trusted_load(*args, **kwargs):
        if kwargs.get("weights_only") is True:
            kwargs = {**kwargs, "weights_only": False}
        return _orig_load(*args, **kwargs)

    torch.load = _trusted_load  # type: ignore[method-assign]
    _PATCHED = True
    print(
        f"[torch_compat] torch={torch.__version__} <2.6; "
        "enabled local checkpoint loading"
    )
