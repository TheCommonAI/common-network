"""Run artifact tests in an environment without torch/numpy/mlx.

Stubs the heavy commonnet modules that the package __init__ pulls in so the
artifact + serve tests can run with only the standard library.
"""
import sys
import types
import unittest


def stub_module(name, exports=None):
    mod = types.ModuleType(name)
    if exports:
        for k, v in exports.items():
            setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


# Minimal stand-ins for the classes the commonnet package exports.
class BlockRange:
    def __init__(self, *args, **kwargs):
        pass


class BlockEndpoint:
    pass


class Client:
    pass


class LocalTransport:
    pass


class Transport:
    pass


stub_module("torch")
stub_module("numpy")
stub_module("mlx")
stub_module("mlx.core")
stub_module("mlx_lm")
stub_module("transformers")
stub_module("transformers.models.qwen3.modeling_qwen3")

stub_module("commonnet.block", {"BlockRange": BlockRange})
stub_module("commonnet.client", {
    "BlockEndpoint": BlockEndpoint,
    "Client": Client,
    "LocalTransport": LocalTransport,
    "Transport": Transport,
})
# serve.py error-handling path imports this exception; keep its real base class.
stub_module("commonnet.netclient", {
    "NetworkUnreachable": type("NetworkUnreachable", (RuntimeError,), {}),
})

# The package __init__ imports these two; the rest of the suite only needs
# commonnet.artifacts and commonnet.serve (which itself imports chatui).
loader = unittest.TestLoader()
suite = loader.loadTestsFromName("commonnet.tests.test_artifacts")
runner = unittest.TextTestRunner(verbosity=2)
result = runner.run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
