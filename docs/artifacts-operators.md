# Operator guide: artifacts

Artifacts are structured, interactive model replies: charts, tables, forms, calculators, dashboards, diagrams, and documents. They travel as ordinary markdown fenced blocks (`` ```common-artifact ``), so any OpenAI-compatible client can receive them; the chat page renders them interactively.

This guide is for the person running a Common Network node. It covers turning artifacts on and off, choosing models, understanding context costs, and the security model.

## Enabling and disabling

Artifacts are **enabled by default**. A client must still explicitly opt in on each request by sending `"artifacts": true`; a plain OpenAI client that does not send the flag sees a plain text server.

To disable artifacts entirely:

- CLI: `python -m commonnet.serve --no-artifacts ...`
- Environment: `COMMONNET_ARTIFACTS=0` (also accepts `false`, `off`, `no`)

When disabled, the server:

- rejects `"artifacts": true` requests with a clear error;
- stops serving the browser chat page at `GET /`;
- does not load or inject any artifact instruction text.

`commonnet.serve.artifacts_enabled()` is the single gate; anything that checks it uses the same environment variable.

## Model selection

Any instruction-following model can in principle emit `` ```common-artifact `` blocks, but artifact quality varies sharply with model capability:

- **Small local models** (e.g. early Llama 3.x variants) often garble JSON, forget to close fences, or emit several artifacts in one reply. The prompt instructs models to emit **at most one artifact per reply**, which mitigates this.
- **Larger / newer models** (e.g. `kimi-k3:cloud` in testing) reliably produce valid artifacts and follow the one-per-reply rule.

If you run your own model through Ollama, start with a capable general-purpose chat model and test with a simple chart request. The full contract the model is shown lives in `commonnet/ARTIFACTS.md`; the compact per-request prompt is `commonnet/ARTIFACT_PROMPT.md`.

## Running against the real Common AI Network

Artifacts work the same way whether the server uses a local model or the layer network. Start the server with a network manifest or peer URL:

```bash
python -m commonnet.serve --network commonnet/networks/default.json --port 11440
```

When a request includes `"artifacts": true`, `serve.py` appends the compact instructions to the system message **before** calling `NetworkBackend.encode_chat()`. The network peers see only the composed prompt; the artifact fence parsing and extraction happen in the server after the tokens come back. This means:

- No peer changes are required to support artifacts.
- Any model accessible through the network can produce artifacts as long as it follows the prompt.
- The same `--no-artifacts` / `COMMONNET_ARTIFACTS=0` flag disables the feature on network-backed nodes too.

If you already have an Ollama-backed demo server running for testing, the behavior is identical; only the `--network` argument differs.

## Context costs

Two cost differences matter when artifacts are enabled:

1. **Instruction overhead.** When a request opts in with `"artifacts": true`, the server appends the artifact instructions to the system message. `ARTIFACT_PROMPT.md` is intentionally compact; the full reference at `ARTIFACTS.md` is available for model authors but is not injected per request.
2. **Completion budget.** A normal chat request defaults to `max_tokens: 256`. An artifact request defaults to the full remaining budget (`HARD_MAX_TOKENS = 4096`), because a cut-off fence makes the whole artifact invalid. Explicit `max_tokens` or `max_completion_tokens` from the client still wins.

## Security model

Artifacts are designed to be **fully offline**. Nothing in a valid artifact may fetch external resources, write to browser storage, navigate the host page, or communicate with other windows. The supported artifact types are all structured data (charts, tables, forms, calculators, dashboards, diagrams, documents). They are validated server-side and rendered by dedicated, type-specific client code. The chat page does not execute arbitrary HTML or JavaScript from artifacts.

### Server-side validation

Every artifact is parsed and checked by `commonnet.artifacts.validate()` before it is delivered. Validation enforces the schema, size limits, and type-specific rules (for example, calculator expressions are parsed as pure arithmetic and cannot call general JavaScript functions).

### Client-side hardening

The chat page uses a strict Content-Security-Policy and never renders arbitrary HTML from an artifact. As a defense-in-depth measure, `frame-src 'none'` is set so the page cannot be framed or embed child frames.

### Important limitations

- The supported types are intentionally limited. General HTML apps are **not supported** in this version; any artifact with `type: html` is rejected at validation time.
- Models may still produce unwanted text or invalid structured data. Invalid artifacts are surfaced as `artifact_error` events and are not rendered.

## Deployment checklist

Before exposing an artifact-enabled node:

- [ ] Decide whether to leave artifacts enabled. Default is on; set `COMMONNET_ARTIFACTS=0` to disable.
- [ ] Confirm your model can follow the one-artifact-per-reply rule.
- [ ] Verify the chat page is only reachable on loopback (`serve.py` checks the `Host` header).
- [ ] Review that your upstream reverse proxy, if any, does not loosen the loopback restriction.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model replies are cut off mid-artifact | `max_tokens` too low | Artifact requests default to 4096; an explicit low `max_tokens` overrides it |
| Browser shows raw JSON instead of a chart | Client did not opt in, or artifact is invalid | Send `"artifacts": true`; check `artifact_error` events |
| Model emits multiple artifacts at once | Model too weak or ignoring instructions | Use a stronger model; the prompt explicitly says one per reply |
| "Artifacts disabled" error | `COMMONNET_ARTIFACTS=0` or `--no-artifacts` | Re-enable or send requests without `"artifacts": true` |

## References

- `commonnet/ARTIFACTS.md` — full model-facing contract.
- `commonnet/ARTIFACT_PROMPT.md` — compact per-request prompt.
- `commonnet/artifacts.py` — validator and instruction loader.
- `commonnet/chatui.py` — browser renderer and CSP sandbox.
- `docs/artifacts.md` — architecture overview for developers.
