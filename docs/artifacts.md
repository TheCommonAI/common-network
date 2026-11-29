# Artifacts

An artifact is structured, interactive content inside an assistant reply: a chart, a table, a
form, a calculator, a dashboard, a diagram, or a document. Prose stays prose; the interactive part travels as a fenced block:

    ```common-artifact
    {"version": 1, "id": "loan-calc", "revision": 1, "type": "calculator",
     "title": "Loan calculator", "description": "...", "dependencies": [],
     "content": {...}}
    ```

## Why fenced code and not tool calling or JSON mode

The network serves many different open-weight models, and the route that answers a request is
whichever peers are online right now. Tool calling, JSON mode, and structured outputs are all
server-side features of specific serving stacks; none of them can be assumed of every model this
network will ever run. Plain text fenced blocks can. Every instruction-following model produces
markdown code fences reliably, they survive being tokenised and detokenised, and any client that
does not understand them degrades gracefully to a visible code block instead of an error.

The same reasoning rules out streaming partial JSON objects or a parallel side channel: the fence
is the whole contract, readable by the model writing it, the server parsing it, and the client
rendering it, without any of the three ever meeting.

## The three parties

- **The model** receives a compact prompt from `commonnet/ARTIFACT_PROMPT.md` via
  `artifacts.build_instructions()` whenever a request opts in with `"artifacts": true`. The full
  authoritative reference lives in `commonnet/ARTIFACTS.md` for models that need the complete
  specification. Models are told to use an artifact when it genuinely helps and to answer in
  ordinary prose otherwise.
- **The server** (`commonnet.artifacts` plus `commonnet.serve`) pulls blocks out of the token
  stream without disturbing the surrounding prose, and validates each block against the schema.
  A valid block reaches an opted-in client once, complete: as `{"artifact": {...}}` on the stream,
  or in `message.artifacts` on a batch reply. A malformed block is never rendered and never
  crashes the conversation — it surfaces as an `artifact_error` for opted-in clients, or degrades
  to ordinary text for everyone else. An unterminated block becomes plain text; a block that
  outgrows the size cap mid-stream is handed back as text rather than buffered without bound.
- **The client** — the chat page served at `GET /` on the local node, or any OpenAI-compatible
  consumer — renders valid blocks and never has to trust raw model output. Terminal clients
  (common-chat, `common ask`) only notice artifacts; the browser is where they live.

## What an artifact may never do

Everything an artifact needs must be inside the block. `dependencies` is always `[]`. There are
no external URLs, scripts, stylesheets, fonts, images, frames, network calls, cookies, or browser
storage. The structured types are validated server-side, rendered by dedicated, type-specific client
code, and never executed as arbitrary HTML or JavaScript. Interactive state is plain JSON, small and
shallow, and calculators evaluate arithmetic with an expression parser, never `eval`.

## Schema in one paragraph

Version 1. The envelope: integer `version`, slug `id`, integer `revision` starting at 1, `type`
(one of the seven above), short `title`, optional `description`, `dependencies: []`, optional
`state`, and `content`. The per-type content shapes are defined by `artifacts.check()` and
documented in `commonnet/ARTIFACTS.md`; `build_instructions()` returns the compact prompt from
`commonnet/ARTIFACT_PROMPT.md`. The schema has three homes — validation code, the reference
document, and the system prompt — and they must change together. `commonnet/artifacts_schema.json`
is a machine-readable companion. Size caps apply throughout (block size, title and description
length, series and row counts, state depth and breadth) and are listed in `commonnet/artifacts.py`.

## Where the contract lives

- `commonnet/ARTIFACT_PROMPT.md` — the compact prompt injected into artifact requests by
  `artifacts.build_instructions()`.
- `commonnet/ARTIFACTS.md` — the full model-facing reference document. This is the document any
  model can be pointed to when it needs the complete specification.
- `commonnet/artifacts_schema.json` — a machine-readable JSON Schema companion for tooling and
  automated checks.
- `commonnet/artifacts.py` — the authoritative Python validator (`validate()`, `check()`) and the
  instruction loader. The Markdown document and the validator must stay in lockstep; tests enforce
  that the examples in `ARTIFACTS.md` validate and that the schema constants match.

## Editing

A conversation keeps its artifacts. To change one, the model emits a new block with the same
`id`, the `revision` incremented by one, and the complete updated artifact — never a diff. The
chat page keeps the revision history and can show earlier versions. A genuinely new thing gets a
fresh `id`.

## Serving and disabling

A request opts in with `"artifacts": true`; a plain OpenAI client sees a plain server. Artifact
requests default to the full remaining token budget rather than the 256-token chat default,
because a cut-off artifact is always invalid. `--no-artifacts` (or `COMMONNET_ARTIFACTS=0`)
rejects `artifacts` requests with a clear error and stops serving the chat page. The chat page
itself answers loopback browsers only — a remote Host header gets nothing, so DNS rebinding
cannot turn the page against the machine it runs on.
