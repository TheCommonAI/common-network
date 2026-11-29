"""Demo artifact server on http://127.0.0.1:11440/.

Stubs the heavy model/network dependencies so the chat page can be opened and
the artifact pipeline can be exercised without torch/numpy/mlx installed.
The backend always returns a short reply containing one chart artifact.
"""
import json
import sys
import types


def stub_module(name, exports=None):
    mod = types.ModuleType(name)
    if exports:
        for k, v in exports.items():
            setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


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
stub_module("commonnet.netclient", {
    "NetworkUnreachable": type("NetworkUnreachable", (RuntimeError,), {}),
})

from commonnet.serve import make_server


class TextTokenizer:
    """One character per token id, so the fake backend can 'generate' any string."""
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeStream:
    def __init__(self, ids):
        self.ids, self.closed = list(ids), False

    def __iter__(self):
        return self

    def __next__(self):
        if not self.ids:
            raise StopIteration
        return self.ids.pop(0)

    def close(self):
        self.closed = True


class FakeBackend:
    model_name = "Tiny"
    tokenizer = TextTokenizer()

    def __init__(self, text):
        self.text = text
        self.messages = None
        self.last_max_tokens = None

    def encode_chat(self, messages, template_kwargs):
        self.messages = messages
        return list(range(sum(len(m["content"]) for m in messages)))

    def stream(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.last_max_tokens = max_tokens
        return FakeStream(ord(c) for c in self.text[:max_tokens])

    def health(self):
        return {"state": "up"}


CHART_ARTIFACT = {
    "version": 1,
    "id": "demo-chart",
    "revision": 1,
    "type": "chart",
    "title": "Demo chart",
    "description": "Hover bars for values. Click legend to toggle series.",
    "dependencies": [],
    "content": {
        "kind": "bar",
        "categories": ["Q1", "Q2", "Q3", "Q4"],
        "series": [
            {"name": "Revenue", "data": [120, 195, 90, 270]},
            {"name": "Costs", "data": [80, 110, 70, 140]},
        ],
        "y_label": "$k",
    },
}

CALC_ARTIFACT = {
    "version": 1,
    "id": "demo-loan-calc",
    "revision": 1,
    "type": "calculator",
    "title": "Loan calculator",
    "description": "Edit values, then Apply to model to evolve this artifact.",
    "dependencies": [],
    "content": {
        "inputs": [
            {"key": "p", "label": "Loan", "kind": "number", "default": 300000, "unit": "$"},
            {"key": "r", "label": "Rate", "kind": "number", "default": 5.5, "unit": "%"},
            {"key": "y", "label": "Years", "kind": "slider", "min": 5, "max": 30, "step": 1, "default": 25},
        ],
        "outputs": [
            {"label": "Monthly", "expression": "p * (r / 100 / 12) / (1 - pow(1 + r / 100 / 12, -y * 12))", "unit": "$"},
        ],
    },
}

ARTIFACT_REPLY = (
    "Chart and calculator:\n\n"
    "```common-artifact\n"
    + json.dumps(CHART_ARTIFACT, separators=(",", ":"))
    + "\n```\n\n"
    "```common-artifact\n"
    + json.dumps(CALC_ARTIFACT, separators=(",", ":"))
    + "\n```"
)


if __name__ == "__main__":
    backend = FakeBackend(ARTIFACT_REPLY)
    server = make_server(backend, 11440, max_context=100_000, allow_artifacts=True)
    print(f"Serving chat UI + artifacts demo on http://127.0.0.1:{server.server_address[1]}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    finally:
        server.shutdown()
        server.server_close()
