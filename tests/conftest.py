"""Skip gpu-marked tests automatically when no Colab runtime is available."""
import pytest

try:
    import tabpfn  # noqa: F401

    _TABPFN_AVAILABLE = True
except ImportError:
    _TABPFN_AVAILABLE = False


def pytest_collection_modifyitems(config, items):
    if _TABPFN_AVAILABLE:
        return
    skip_gpu = pytest.mark.skip(reason="tabpfn not importable: no Colab runtime")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
