"""Try the chat page and its artifact renderers without a model or a network.

    python scripts/demo_artifacts.py        # then open http://127.0.0.1:11440/ in a browser

Starts the real serving layer (commonnet.serve.make_server) with a fake backend that answers
every message with the same canned reply: prose, a chart, an interactive calculator, a formatted
document, and one deliberately broken block so the graceful failure card shows too. Whatever you
type gets the demo reply -- the point is exercising the page, the streaming parser, and every
renderer, not the model. No torch, no weights, no peers; Ctrl+C stops it.

Pair it with fake_status.py to try the terminal clients against the same fake reply:

    python scripts/demo_artifacts.py            # terminal 1
    python scripts/fake_status.py --speed 4     # terminal 2: wait for `up`
    python chat/chat.py --no-update "anything"  # terminal 3: artifact notice, no raw JSON
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The real package __init__ pulls in torch, which a demo machine may not have. Stub the five
# heavy modules before importing serve; nothing the demo touches uses them. The exception
# hierarchy mirrors the real modules precisely so serve's error classification still works.
def _stub() -> None:
    block = types.ModuleType("commonnet.block")
    block.BlockRange = type("BlockRange", (), {})
    client = types.ModuleType("commonnet.client")
    for name in ("BlockEndpoint", "Client", "LocalTransport", "Transport"):
        setattr(client, name, type(name, (), {}))
    net_client = types.ModuleType("commonnet.net.client")
    net_client.BlockError = type("BlockError", (Exception,), {})
    net_client.RemoteError = type("RemoteError", (net_client.BlockError,), {})
    net_client.Unreachable = type("Unreachable", (net_client.BlockError,), {})
    placement = types.ModuleType("commonnet.mesh.placement")
    placement.NoRoute = type("NoRoute", (Exception,), {})
    netclient = types.ModuleType("commonnet.netclient")
    netclient.NetworkUnreachable = type("NetworkUnreachable", (Exception,), {})
    sys.modules.update({
        "commonnet.block": block, "commonnet.client": client,
        "commonnet.net.client": net_client, "commonnet.mesh.placement": placement,
        "commonnet.netclient": netclient,
    })


_stub()

import json  # noqa: E402

from commonnet.serve import make_server  # noqa: E402

PORT = 11440

_CHART = {
    "version": 1, "id": "demo-sales", "revision": 1, "type": "chart",
    "title": "Revenue by quarter", "description": "An interactive chart built by the artifact pipeline.",
    "dependencies": [],
    "content": {"kind": "bar", "categories": ["Q1", "Q2", "Q3", "Q4"],
                "series": [{"name": "Revenue", "data": [12, 19, 9, 27]}],
                "colors": ["#4C7A9C"], "y_label": "$k"},
}
_CALC = {
    "version": 1, "id": "demo-interest", "revision": 1, "type": "calculator",
    "title": "Compound interest", "description": "Drag the sliders; the outputs update live.",
    "dependencies": [],
    "content": {"inputs": [
        {"key": "principal", "label": "Starting amount", "kind": "number", "default": 1000, "unit": "$"},
        {"key": "rate", "label": "Yearly rate", "kind": "slider", "min": 0, "max": 15, "step": 0.5,
         "default": 5, "unit": "%"},
        {"key": "years", "label": "Years", "kind": "slider", "min": 1, "max": 30, "step": 1, "default": 10}],
        "outputs": [
            {"label": "Final amount", "expression": "principal * (1 + rate / 100) ^ years", "unit": "$"},
            {"label": "Total interest", "expression": "principal * (1 + rate / 100) ^ years - principal",
             "unit": "$"}]},
}
_DOC = {
    "version": 1, "id": "demo-notes", "revision": 1, "type": "document",
    "title": "Demo notes", "description": "A formatted document artifact.",
    "dependencies": [],
    "content": {"format": "markdown", "markdown": "# Demo notes\n\n- Charts, tables, calculators, and documents are all offline.\n- No external resources are ever loaded."},
}

# One assistant turn: prose around every block, then a malformed block on purpose. The broken
# one must surface as an error card in the page and leave the prose around it intact.
REPLY = """Here is the demo reply. It holds three artifacts and one broken block.

First, a chart:

```common-artifact
%s
```

Hover the bars. Now a calculator you can actually play with:

```common-artifact
%s
```

Change any input and watch the outputs move. And a formatted document artifact:

```common-artifact
%s
```

Finally, here is a broken block on purpose -- the model that wrote this forgot how versions work:

```common-artifact
{"version": 99, "id": "oops", "type": "chart", "title": "Broken", "content": {}}
```

Everything around that error card still rendered, which is exactly the point of the format.
""" % (json.dumps(_CHART), json.dumps(_CALC), json.dumps(_DOC))


class _CharTokenizer:
    """One character per token id, so the fake backend can 'generate' any string."""
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _ReplyStream:
    def __init__(self, text):
        self._it = iter(map(ord, text))

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._it)

    def close(self):
        pass


class DemoBackend:
    """The interface serve.py needs: encode_chat, stream, health, model_name, tokenizer."""
    model_name = "Demo (no model)"
    tokenizer = _CharTokenizer()

    def encode_chat(self, messages, template_kwargs):
        return [0]  # the content is ignored; the reply is always the canned one

    def stream(self, prompt_ids, max_tokens, temperature, top_p, seed):
        return _ReplyStream(REPLY[:max_tokens])

    def health(self):
        return {"state": "up"}


def main() -> int:
    server = make_server(DemoBackend(), PORT)
    try:
        print(f"demo backend up. open http://127.0.0.1:{PORT}/ in your browser and send any message.", flush=True)
        print("(Ctrl+C stops it; nothing was installed and no model or network is involved.)", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
