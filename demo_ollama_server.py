"""Demo artifact server backed by a real Ollama model.

This replaces the fake backend with Ollama's local API, so the model actually
reads the prompt (and the artifact instructions) and generates a fresh reply.

Run with a model you have pulled, for example:

    python demo_ollama_server.py llama3.1
    python demo_ollama_server.py qwen2.5:7b
    python demo_ollama_server.py kimi-k3:cloud

If no model is given, the first available Ollama model is used.
"""
import json
import sys
import types
import urllib.request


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

OLLAMA_HOST = "http://localhost:11434"


class TextTokenizer:
    """One character per token id, matching the FakeBackend convention."""
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class OllamaStream:
    """Wraps Ollama's NDJSON streaming response as an iterator of char token ids."""
    def __init__(self, response):
        self.response = response
        self.closed = False
        self._iterator = self._read()

    def _read(self):
        for line in self.response:
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            chunk = data.get("message", {}).get("content", "")
            for ch in chunk:
                yield ord(ch)
            if data.get("done"):
                break

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iterator)

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.response.close()
            except Exception:
                pass


class OllamaBackend:
    """Backend that forwards chat requests to Ollama's /api/chat endpoint."""
    tokenizer = TextTokenizer()

    def __init__(self, model_name):
        self.model_name = model_name
        self._messages = None
        self.last_max_tokens = None

    def encode_chat(self, messages, template_kwargs):
        self._messages = messages
        return list(range(sum(len(m.get("content", "")) for m in messages)))

    def stream(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.last_max_tokens = max_tokens
        if not self._messages:
            raise RuntimeError("stream called before encode_chat")

        body = {
            "model": self.model_name,
            "messages": self._messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "num_predict": max_tokens,
            },
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama request failed: {e.code} {e.reason}") from e
        return OllamaStream(resp)

    def health(self):
        try:
            with urllib.request.urlopen(f"{OLLAMA_HOST}/api/version", timeout=5) as r:
                version = json.loads(r.read().decode("utf-8")).get("version", "unknown")
            return {"state": "up", "ollama_version": version, "model": self.model_name}
        except Exception as e:
            return {"state": "down", "error": str(e)}


def list_ollama_models():
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", [])]
    except Exception as e:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_HOST}: {e}")


def main():
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        models = list_ollama_models()
        if not models:
            raise SystemExit("No Ollama models found. Pull one with: ollama pull llama3.1")
        model = models[0]
        print(f"No model specified; using first available: {model}")

    backend = OllamaBackend(model)
    health = backend.health()
    if health.get("state") != "up":
        raise SystemExit(f"Ollama health check failed: {health}")

    server = make_server(backend, 11440, max_context=100_000, allow_artifacts=True)
    print(f"Serving chat UI + Ollama artifacts demo on http://127.0.0.1:{server.server_address[1]}/")
    print(f"Model: {model}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
