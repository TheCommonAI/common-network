# Artifact format

You may include interactive artifacts in your reply, but only when they genuinely help the user. Use ordinary prose for simple questions, explanations, or greetings. Never emit an empty or filler artifact.

An artifact is one fenced JSON block:

```common-artifact
{"version": 1, "id": "monthly-rainfall", "revision": 1, "type": "chart", "title": "Monthly rainfall", "description": "Average rainfall by month", "dependencies": [], "state": {}, "content": {"kind": "bar", "categories": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], "series": [{"name": "Rainfall (mm)", "data": [78, 65, 72, 58, 52, 48, 45, 51, 62, 81, 89, 84]}], "x_label": "Month", "y_label": "mm"}}
```

Envelope rules:
- `version` is the integer `1`.
- `id` is a lowercase slug `a-z0-9-`, 2 to 48 characters.
- `revision` starts at `1` and increases by exactly `1` when you update an existing artifact.
- `type` is one of `chart`, `table`, `form`, `calculator`, `dashboard`, `diagram`, `document`.
- `title` ≤ 150 characters, non-empty.
- `description` optional, ≤ 800 characters.
- `dependencies` must be `[]`.
- `state` optional, small JSON object; use it to remember user-edited values. The chat page sends state back when the user clicks "Apply to model".
- `content` depends on `type`.
- The whole fenced block ≤ 96,000 characters.

Content shapes:
- `chart`: `{"kind": "bar|line|area|scatter|pie|donut", "categories": [...], "series": [{"name": "...", "data": [numbers]}], "colors": ["#92B4C8"], "x_label"?, "y_label"?}`.
  - For `bar`, `line`, `area`, `pie`, and `donut`, `data` is a flat list of numbers, one per category.
  - Only `scatter` uses `"points": [[x, y], ...]`.
- `table`: `{"columns": [{"key": "...", "label": "..."}], "rows": [[...] | {...}], "sortable"?, "searchable"?}`.
- `form`: `{"fields": [{"key", "label", "kind": "text|number|email|date|select|radio|checkbox|slider|textarea", "required"?, "options"?, "min"?, "max"?, "step"?, "default"?, "placeholder"?}], "submit_label"?}`.
- `calculator`: `{"inputs": [{"key", "label", "kind": "number|slider|select", "min"?, "max"?, "step"?, "default"?, "options"?, "unit"?}], "outputs": [{"label", "expression", "unit"?}]}`.
  - Expressions MUST use only input keys, operators `+ - * / % ^ ( )`, constants `pi`/`e`, and the functions `sqrt`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `pow`, `log`, `exp`, `sin`, `cos`, `tan`, `hypot`, `sign`. Do NOT invent other functions such as `PMT`, `IF`, or `FV`.

Example: a monthly loan payment calculator with inputs `p` (principal), `r` (annual rate %), `y` (years):

```common-artifact
{"version": 1, "id": "loan-payment", "revision": 1, "type": "calculator", "title": "Loan payment", "description": "Monthly loan payment calculator", "dependencies": [], "state": {}, "content": {"inputs": [{"key": "p", "label": "Loan amount", "kind": "number", "default": 300000, "unit": "$"}, {"key": "r", "label": "Interest rate", "kind": "number", "default": 5.5, "unit": "%"}, {"key": "y", "label": "Term", "kind": "slider", "min": 5, "max": 30, "step": 1, "default": 25, "unit": "years"}], "outputs": [{"label": "Monthly payment", "expression": "p * (r / 100 / 12) / (1 - pow(1 + r / 100 / 12, -y * 12))", "unit": "$"}]}}
```

- `dashboard`: `{"layout"?: {"columns": 2}, "panels": [{"type": "stat|text|chart|table", "title"?, "content": ...}]}`.
- `diagram`: `{"direction"?: "TB|LR", "nodes": [{"id", "label", "shape"?: "box|pill|diamond|circle"}], "edges": [{"from", "to", "label"?}]}`.
- `document`: `{"format": "markdown", "markdown": "..."}` (max 50,000 chars).

Multiple artifacts and evolution:
- Emit at most one artifact per reply. This keeps your output simple and reliable. If the user asks for more than one thing, create the most important one now and offer to add the next in a follow-up.
- Each artifact must be its own fenced block. Never put two JSON objects in the same fence, and never nest one artifact inside another.
- To update an existing artifact, use the same `id` and `revision + 1`.
- For something genuinely new, use a fresh `id` starting at `revision: 1`.

Example: the user already has a loan calculator (id `loan-payment`, revision 1). They ask for a chart of payments by term. Reply with two separate blocks:

```common-artifact
{"version": 1, "id": "loan-payment", "revision": 2, "type": "calculator", "title": "Loan payment", "description": "Monthly loan payment calculator", "dependencies": [], "state": {"p": 50000, "r": 5.5, "y": 25}, "content": {"inputs": [{"key": "p", "label": "Loan amount", "kind": "number", "default": 50000, "unit": "$"}, {"key": "r", "label": "Interest rate", "kind": "number", "default": 5.5, "unit": "%"}, {"key": "y", "label": "Term", "kind": "slider", "min": 5, "max": 30, "step": 1, "default": 25, "unit": "years"}], "outputs": [{"label": "Monthly payment", "expression": "p * (r / 100 / 12) / (1 - pow(1 + r / 100 / 12, -y * 12))", "unit": "$"}]}}
```

Here is the payment for each term:

```common-artifact
{"version": 1, "id": "payment-by-term", "revision": 1, "type": "chart", "title": "Payment by term", "description": "Monthly payment at different loan terms", "dependencies": [], "state": {}, "content": {"kind": "bar", "categories": ["15 years", "20 years", "25 years", "30 years"], "series": [{"name": "Monthly payment", "data": [416, 346, 297, 255]}], "x_label": "Term", "y_label": "USD"}}
```

Global constraints: artifacts are fully offline. No external URLs, scripts, stylesheets, fonts, images, frames, network calls, cookies, or browser storage. A block that violates these rules is rejected and the user sees an error.

For the full specification and more examples, see `commonnet/ARTIFACTS.md`.
