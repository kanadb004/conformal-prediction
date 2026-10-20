"""Issue #5 API discovery: inspect installed tabpfn/tabicl source to find the
exact names of the fixes the wrapper needs (seed, ensemble size, subsampling,
quantile output, class order, row-signature toggle). Run on a Colab runtime;
writes findings to /content/tfm_discovery.txt. Reads HF_TOKEN from the
environment (already in /content/.env, sourced by the caller) -- never typed
into this file.
"""
import importlib
import inspect
import os
import sys

out = []


def section(title):
    out.append("\n" + "=" * 70)
    out.append(title)
    out.append("=" * 70)


def record(label, value):
    out.append(f"{label}: {value}")


def dump_source(obj, name, max_chars=4000):
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError) as e:
        out.append(f"-- could not get source for {name}: {e}")
        return
    out.append(f"-- source for {name} --")
    out.append(src[:max_chars])
    if len(src) > max_chars:
        out.append(f"... [truncated, {len(src)} chars total]")


section("Versions")
for pkg in ["torch", "tabpfn", "tabicl"]:
    try:
        mod = importlib.import_module(pkg)
        record(pkg, getattr(mod, "__version__", "unknown"))
    except Exception as e:
        record(pkg, f"IMPORT FAILED: {e}")

record("python", sys.version)
record("HF_TOKEN set", "HF_TOKEN" in os.environ)

section("torch.cuda availability")
try:
    import torch

    record("cuda.is_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        record("cuda device name", torch.cuda.get_device_name(0))
except Exception as e:
    out.append(f"torch cuda check failed: {e}")

section("tabpfn: top-level module contents")
try:
    import tabpfn

    record("tabpfn.__file__", tabpfn.__file__)
    record("dir(tabpfn)", [n for n in dir(tabpfn) if not n.startswith("_")])
except Exception as e:
    out.append(f"import tabpfn failed: {e}")

section("tabpfn: classifier/regressor constructor signatures")
try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    record("TabPFNClassifier.__init__ signature", inspect.signature(TabPFNClassifier.__init__))
    record("TabPFNRegressor.__init__ signature", inspect.signature(TabPFNRegressor.__init__))
    dump_source(TabPFNClassifier.__init__, "TabPFNClassifier.__init__")
    dump_source(TabPFNRegressor.__init__, "TabPFNRegressor.__init__")
except Exception as e:
    out.append(f"TabPFNClassifier/Regressor import failed: {e}")

section("tabpfn: predict / predict_proba signatures and source")
try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    record("TabPFNRegressor.predict signature", inspect.signature(TabPFNRegressor.predict))
    dump_source(TabPFNRegressor.predict, "TabPFNRegressor.predict")
    record("TabPFNClassifier.predict_proba signature", inspect.signature(TabPFNClassifier.predict_proba))
    dump_source(TabPFNClassifier.predict_proba, "TabPFNClassifier.predict_proba")
except Exception as e:
    out.append(f"predict/predict_proba inspection failed: {e}")

section("tabpfn: class order / classes_ attribute")
try:
    from tabpfn import TabPFNClassifier

    record("has classes_ in source?", "classes_" in inspect.getsource(TabPFNClassifier))
except Exception as e:
    out.append(f"classes_ check failed: {e}")

section("tabpfn: checkpoint / model loading, HF gating")
try:
    import tabpfn
    import tabpfn.base as tabpfn_base

    for name in dir(tabpfn_base):
        if "model" in name.lower() or "checkpoint" in name.lower() or "load" in name.lower():
            out.append(f"candidate: tabpfn.base.{name}")
except Exception as e:
    out.append(f"tabpfn.base inspection failed: {e}")
try:
    import tabpfn.constants as tabpfn_constants

    record("tabpfn.constants contents", [n for n in dir(tabpfn_constants) if not n.startswith("_")])
    dump_source(tabpfn_constants, "tabpfn.constants", max_chars=2000)
except Exception as e:
    out.append(f"tabpfn.constants inspection failed: {e}")

section("tabpfn: row-signature / randomization controls")
try:
    from tabpfn import TabPFNClassifier

    src = inspect.getsource(TabPFNClassifier)
    for kw in ["signature", "n_estimators", "subsampl", "softmax_temperature", "random_state", "fit_mode"]:
        hits = [line for line in src.splitlines() if kw.lower() in line.lower()]
        out.append(f"grep '{kw}' in TabPFNClassifier source -> {len(hits)} hits")
        for h in hits[:10]:
            out.append(f"    {h.strip()}")
except Exception as e:
    out.append(f"row-signature grep failed: {e}")

section("tabpfn: quantile output for regression")
try:
    from tabpfn import TabPFNRegressor

    src = inspect.getsource(TabPFNRegressor)
    for kw in ["quantile", "output_type"]:
        hits = [line for line in src.splitlines() if kw.lower() in line.lower()]
        out.append(f"grep '{kw}' in TabPFNRegressor source -> {len(hits)} hits")
        for h in hits[:15]:
            out.append(f"    {h.strip()}")
except Exception as e:
    out.append(f"quantile grep failed: {e}")

section("tabicl: top-level module contents")
try:
    import tabicl

    record("tabicl.__file__", tabicl.__file__)
    record("dir(tabicl)", [n for n in dir(tabicl) if not n.startswith("_")])
except Exception as e:
    out.append(f"import tabicl failed: {e}")

section("tabicl: classifier/regressor constructor signatures")
try:
    import tabicl

    for cls_name in dir(tabicl):
        if "Classifier" in cls_name or "Regressor" in cls_name:
            cls = getattr(tabicl, cls_name)
            try:
                record(f"{cls_name}.__init__ signature", inspect.signature(cls.__init__))
                dump_source(cls.__init__, f"{cls_name}.__init__")
            except Exception as e:
                out.append(f"{cls_name} inspection failed: {e}")
except Exception as e:
    out.append(f"tabicl classifier/regressor scan failed: {e}")

section("tabicl: quantile support check")
try:
    import tabicl

    for cls_name in dir(tabicl):
        if "Regressor" in cls_name:
            cls = getattr(tabicl, cls_name)
            try:
                src = inspect.getsource(cls)
                hits = [line for line in src.splitlines() if "quantile" in line.lower()]
                out.append(f"grep 'quantile' in {cls_name} source -> {len(hits)} hits")
                for h in hits[:15]:
                    out.append(f"    {h.strip()}")
            except Exception as e:
                out.append(f"{cls_name} quantile grep failed: {e}")
except Exception as e:
    out.append(f"tabicl quantile scan failed: {e}")

section("DONE")
out.append("discovery complete")

with open("/content/tfm_discovery.txt", "w") as f:
    f.write("\n".join(str(x) for x in out))
print("wrote /content/tfm_discovery.txt (%d chars)" % len("\n".join(str(x) for x in out)))
