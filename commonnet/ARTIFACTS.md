# Common Network Artifact Format

This document is the authoritative contract for assistant-created artifacts in the Common Network chat interface. Any model generating a reply for a request with `"artifacts": true` should follow it.

An artifact is a self-contained, interactive object embedded in the assistant's text as a fenced code block. It is validated by the server and rendered by the chat page. If it is malformed, the user sees an error instead of your work, so follow the format precisely.

## When to create an artifact

Create an artifact when interactive or structured output genuinely helps the user: a chart to explore data, a calculator to play with numbers, a form to collect input, a dashboard to summarize metrics, a diagram to show steps, or a document for formatted text.

Answer in ordinary prose when an artifact would add no value. Never emit an empty or filler artifact.

## The fence

Write exactly one JSON object per fenced block. Use the info string `common-artifact` and nothing else.

```common-artifact
{"version": 1, "id": "quarterly-sales", "revision": 1, "type": "chart", "title": "Quarterly sales", "description": "Revenue by quarter", "dependencies": [], "state": {}, "content": {"kind": "bar", "categories": ["Q1", "Q2", "Q3", "Q4"], "series": [{"name": "Revenue", "data": [12000, 19500, 9000, 27000]}], "y_label": "USD"}}
```

Put explanation in normal text before or after the block. Never put explanatory prose inside the JSON or the fence.

## Envelope rules

Every artifact is a single JSON object with these fields:

- `version`: integer `1`.
- `id`: a lowercase slug using only `a-z`, `0-9`, and `-`, 2 to 48 characters long. Use descriptive ids like `monthly-rainfall` or `home-loan-calc`.
- `revision`: integer starting at `1`. Increment by exactly `1` each time you edit an existing artifact.
- `type`: one of `chart`, `table`, `form`, `calculator`, `dashboard`, `diagram`, `document`.
- `title`: non-empty string, maximum 150 characters.
- `description`: optional string, maximum 800 characters. Use it to tell the user what the artifact does.
- `dependencies`: must be `[]`. Artifacts are fully offline and cannot load anything external.
- `state`: optional JSON object. Keep it small: at most 100 keys and no deeper than 6 levels. Use it to remember values the user changes (calculator inputs, form values, hidden chart series). The chat page sends the current state back when the user clicks "Apply to model".
- `content`: depends on `type` (see below).

The entire fenced block, including the fence itself, must not exceed 96,000 characters.

## Global constraints

Artifacts must be completely self-contained and offline:

- `dependencies` is always `[]`.
- No external URLs, scripts, stylesheets, fonts, images, frames, network calls, cookies, or browser storage.
- A block that violates these rules is rejected and the user sees an error.

## Per-type content reference

### chart

```common-artifact
{"version": 1, "id": "quarterly-sales", "revision": 1, "type": "chart", "title": "Quarterly sales", "description": "Revenue and costs by quarter", "dependencies": [], "state": {}, "content": {"kind": "bar", "categories": ["Q1", "Q2", "Q3", "Q4"], "series": [{"name": "Revenue", "data": [12000, 19500, 9000, 27000]}, {"name": "Costs", "data": [8000, 11000, 7000, 14000]}], "x_label": "Quarter", "y_label": "USD"}}
```

- `kind`: one of `bar`, `line`, `area`, `scatter`, `pie`, `donut`.
- `categories`: optional list of labels. Required for `pie` and `donut`. Up to 500 labels.
- `series`: list of 1 to 12 series objects.
  - For `scatter`, each series has `points: [[x, y], ...]` with up to 1000 points.
  - For all other kinds, each series has `name` and `data`, a list of 1 to 1000 numbers.
  - If `categories` is given, every `data` list must have the same length as `categories`.
- `colors`: optional list of up to 16 hex colors like `#92B4C8`.
- `x_label`, `y_label`: optional strings.
- `pie` and `donut` accept exactly one series and require `categories`.

### table

```common-artifact
{"version": 1, "id": "staff-table", "revision": 1, "type": "table", "title": "Staff", "description": "Team members and roles", "dependencies": [], "state": {}, "content": {"columns": [{"key": "name", "label": "Name"}, {"key": "role", "label": "Role"}, {"key": "start", "label": "Started"}], "rows": [["Alex", "Engineer", "2023-04"], ["Sam", "Designer", "2024-01"]], "sortable": true, "searchable": true}}
```

- `columns`: list of 1 to 24 objects with `key` and `label` strings. Keys must be unique.
- `rows`: list of up to 2000 rows. Each row is either a list with one value per column, or an object whose values are strings, numbers, booleans, or null.
- `sortable`: optional boolean (default true in the UI).
- `searchable`: optional boolean (default true in the UI).

### form

```common-artifact
{"version": 1, "id": "booking-form", "revision": 1, "type": "form", "title": "Booking request", "description": "Request a meeting time", "dependencies": [], "state": {}, "content": {"fields": [{"key": "name", "label": "Your name", "kind": "text", "required": true}, {"key": "guests", "label": "Guests", "kind": "number", "min": 1, "max": 10}, {"key": "room", "label": "Room", "kind": "select", "options": ["Red", "Blue", "Green"], "required": true}], "submit_label": "Request"}}
```

- `fields`: list of 1 to 40 field objects. Each has:
  - `key`: unique string.
  - `label`: string.
  - `kind`: one of `text`, `number`, `email`, `date`, `select`, `radio`, `checkbox`, `slider`, `textarea`.
  - `required`: optional boolean.
  - `options`: required for `select` and `radio`, 1 to 100 strings.
  - `min`, `max`, `step`: optional numbers (required `min` and `max` for `slider`).
  - `default`, `placeholder`: optional.
- `submit_label`, `result_title`, `result_template`: optional strings. `result_template` can use `{{key}}` placeholders.

### calculator

```common-artifact
{"version": 1, "id": "loan-calc", "revision": 1, "type": "calculator", "title": "Loan calculator", "description": "Estimate monthly repayments", "dependencies": [], "state": {}, "content": {"inputs": [{"key": "principal", "label": "Loan amount", "kind": "number", "default": 300000, "unit": "$"}, {"key": "rate", "label": "Interest rate", "kind": "number", "default": 5.5, "unit": "%"}, {"key": "years", "label": "Term", "kind": "slider", "min": 5, "max": 30, "step": 1, "default": 25, "unit": "years"}], "outputs": [{"label": "Monthly payment", "expression": "principal * (rate / 100 / 12) / (1 - pow(1 + rate / 100 / 12, -years * 12))", "unit": "$"}]}}
```

- `inputs`: list of 1 to 30 objects with `key`, `label`, and `kind` (`number`, `slider`, or `select`). Sliders need `min` and `max`. Selects need `options`.
- `outputs`: list of 1 to 30 objects with `label` and `expression`.
- Expressions use the input keys as variables, operators `+ - * / % ^ ( )`, constants `pi` and `e`, and functions: `sqrt`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `pow`, `log`, `exp`, `sin`, `cos`, `tan`, `hypot`, `sign`.

### dashboard

```common-artifact
{"version": 1, "id": "ops-dashboard", "revision": 1, "type": "dashboard", "title": "Operations dashboard", "description": "Key metrics for today", "dependencies": [], "state": {}, "content": {"layout": {"columns": 2}, "panels": [{"type": "stat", "title": "Orders", "content": {"value": 128, "label": "today", "delta": "+12"}}, {"type": "text", "title": "Note", "content": {"markdown": "All systems operational."}}, {"type": "chart", "title": "Hourly orders", "content": {"kind": "bar", "categories": ["08", "09", "10", "11", "12"], "series": [{"name": "Orders", "data": [12, 19, 23, 15, 31]}]}}, {"type": "table", "title": "Top items", "content": {"columns": [{"key": "item", "label": "Item"}, {"key": "qty", "label": "Qty"}], "rows": [["Latte", 45], ["Espresso", 32]]}}]}}
```

- `layout`: optional object with `columns` (1 to 4) and/or `rows` (1 to 8).
- `panels`: list of 1 to 24 objects. Each panel has a `type` and optional `title`.
  - `stat`: `content.value` (string, number, boolean, or null), `content.label`, optional `content.delta`.
  - `text`: `content.markdown` (string, max 4000 characters).
  - `chart`: `content` is a chart object as defined above.
  - `table`: `content` is a table object as defined above.

### diagram

```common-artifact
{"version": 1, "id": "request-flow", "revision": 1, "type": "diagram", "title": "Request flow", "description": "How a request travels through the network", "dependencies": [], "state": {}, "content": {"direction": "LR", "nodes": [{"id": "client", "label": "Client", "shape": "box"}, {"id": "router", "label": "Router", "shape": "pill"}, {"id": "peer", "label": "Peer", "shape": "circle"}, {"id": "response", "label": "Response", "shape": "diamond"}], "edges": [{"from": "client", "to": "router", "label": "ask"}, {"from": "router", "to": "peer", "label": "route"}, {"from": "peer", "to": "response", "label": "answer"}]}}
```

- `direction`: optional, `TB` (top-to-bottom) or `LR` (left-to-right); default `TB`.
- `nodes`: list of 1 to 80 objects with `id` and `label`. Optional `shape`: `box`, `pill`, `diamond`, `circle`; default `box`.
- `edges`: optional list of up to 160 objects with `from` and `to` (both node ids) and optional `label`.

### document

```common-artifact
{"version": 1, "id": "meeting-notes", "revision": 1, "type": "document", "title": "Meeting notes", "description": "Notes from the stand-up", "dependencies": [], "state": {}, "content": {"format": "markdown", "markdown": "# Stand-up notes\n\n- Reviewed the artifact spec.\n- Agreed on the offline-only rule."}}
```

- `format`: must be `markdown`.
- `markdown`: non-empty string, maximum 50,000 characters.


## Evolution and revisions

To change an artifact already in the conversation, emit a new block with:

- the same `id`,
- `revision` incremented by exactly `1`,
- the complete updated artifact (never a diff),
- the user's `state` preserved when it makes sense.

Leave `id` and `revision` untouched when only referring to an artifact. Create a fresh `id` for something genuinely new.

## Quick reference

- Fence: ```` ```common-artifact ````
- Envelope: `version`, `id` (slug), `revision` (int ≥ 1), `type`, `title`, `description`?, `dependencies` = `[]`, `state`? (small), `content`.
- Types: `chart`, `table`, `form`, `calculator`, `dashboard`, `diagram`, `document`.
- Rules: one JSON object per block, offline-only, no external resources.
- Evolution: same `id`, `revision + 1`, complete artifact, preserve user state.
