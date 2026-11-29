"""AI artifacts: structured, interactive content in model replies.

An artifact is a fenced block in the assistant's text:

    ```common-artifact
    {"version": 1, "id": "loan-calc", "revision": 1, "type": "calculator",
     "title": "Loan calculator", "description": "...", "dependencies": [],
     "content": {...}}
    ```

The fence format is the contract between three parties that never meet:

- the model, told the format through build_instructions(), which reads
  commonnet/ARTIFACTS.md (injected by serve.py when a request passes
  "artifacts": true);
- this module, which pulls blocks out of a token stream without disturbing the
  prose around them and validates what it finds;
- the client (the chat UI at GET /, or any OpenAI-compatible consumer), which
  renders valid blocks and never has to trust raw model output.

Plain fenced code was chosen over tool calling or JSON mode because the network
serves many different open-weight models and none of those capabilities can be
assumed of all of them (see docs/artifacts.md). Any markdown client degrades
gracefully to a code block.

Validation is strict and rejecting is graceful: a malformed block is never
rendered and never crashes the conversation -- it surfaces as an
"artifact_error" event (opted-in clients) or as ordinary text (everyone else).
Nothing in a valid artifact may reach the network, local storage, or the host
page: `html` content is scanned for network/storage references and rendered in
a sandboxed iframe whose CSP forbids them, so validation and isolation are two
independent layers, either of which alone is sufficient for honest output.
"""
from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = 1
FENCE_INFO = "common-artifact"                     # the info string that opens a block
FENCE = "```" + FENCE_INFO

# One artifact never needs more than this. Past it, an unterminated block is
# handed back as text, unmodified -- a model that never closes its fence cannot
# grow a server's (or a client's) buffer without bound.
MAX_ARTIFACT_CHARS = 96_000
MAX_TITLE_CHARS = 150
MAX_DESCRIPTION_CHARS = 800
MAX_STATE_KEYS = 100
MAX_STATE_DEPTH = 6
MAX_HTML = MAX_ARTIFACT_CHARS

TYPES = ("chart", "table", "form", "calculator", "dashboard", "diagram", "document")

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,47}$")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3,8}$")

# Anything in this list would let the artifact reach past its sandbox: the
# network, browser storage, or other documents. A match rejects the block --
# the model is told the same rules, so honest output never trips it.
_HTML_FORBIDDEN = re.compile(r"""
    https?\s*:?\s*/\s*/           # http:// or https://, even with spaces
    |url\s*\(                     # CSS url() loads
    |@import\b
    |fetch\s*\(                   # fetch API
    |xml\s*http\s*request         # XMLHttpRequest
    |websocket|eventsource|sendbeacon
    |import\s*\(                  # dynamic import()
    |eval\s*\(                    # eval execution
    |Function\s*\(                # Function constructor
    |setTimeout\s*\(|setInterval\s*\(  # string-based timers
    |localstorage|sessionstorage|indexeddb|document\s*\.\s*cookie
    |<\s*/?\s*(iframe|object|embed|link|audio|video|source|img|track|base|form)\b
    |<\s*meta[^>]*http-equiv\s*=\s*['"]?\s*refresh  # meta refresh redirects
    |javascript\s*:               # javascript: URLs
    |blob\s*:                     # blob URLs
    |filesystem\s*:               # filesystem URLs
    |window\s*\.\s*(open|location|parent|top|opener|name)
    |self\s*\.\s*location|top\s*\.\s*location|document\s*\.\s*location|location\s*\.\s*(href|assign|replace)|location\s*=
    |document\s*\.\s*domain
    |history\s*\.\s*(pushState|replaceState)
    |src\s*=\s*['"]?\s*\S        # any src= load
    |href\s*=\s*['"]?\s*\S       # any href link
    |ping\s*=\s*['"]?\s*\S       # <a ping> tracking
    |srcdoc\s*=\s*['"]?\s*\S     # iframe srcdoc
    |postMessage\s*\(             # cross-window messaging
    |\.open\s*\(                 # window.open / parent.open
""", re.IGNORECASE | re.VERBOSE)

_EXPR_FUNCS = ("sqrt", "abs", "min", "max", "round", "floor", "ceil", "pow",
               "log", "exp", "sin", "cos", "tan", "hypot", "sign")
_EXPR_CONSTS = ("pi", "e")
_EXPR_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>[+\-*/%^(),]))")


def _is_json_scalar(value) -> bool:
    return value is None or type(value) in (str, bool) or _is_number(value)


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_json_tree(value, depth=0) -> str | None:
    """Interactive `state` reaches the renderer verbatim: it must be plain JSON, small, and shallow."""
    if depth > MAX_STATE_DEPTH:
        return f"state nests deeper than {MAX_STATE_DEPTH} levels"
    if isinstance(value, dict):
        if len(value) > MAX_STATE_KEYS:
            return f"state has more than {MAX_STATE_KEYS} keys"
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 80:
                return "state keys must be short strings"
            why = _check_json_tree(item, depth + 1)
            if why:
                return why
    elif isinstance(value, list):
        for item in value:
            why = _check_json_tree(item, depth + 1)
            if why:
                return why
    elif isinstance(value, str):
        if len(value) > 2000:
            return "state strings must be under 2000 characters"
    elif not _is_json_scalar(value):
        return "state values must be JSON scalars"
    return None


def _check_colors(colors) -> str | None:
    if colors is None:
        return None
    if not isinstance(colors, list) or len(colors) > 16 or not all(isinstance(c, str) and _HEX_COLOR_RE.match(c) for c in colors):
        return "colors must be hex strings like #92B4C8"
    return None


def _check_chart(content, errors, prefix="content"):
    kind = content.get("kind")
    if kind not in ("bar", "line", "area", "scatter", "pie", "donut"):
        errors.append(f'{prefix}.kind must be one of bar, line, area, scatter, pie, donut')
        return
    why = _check_colors(content.get("colors"))
    if why:
        errors.append(f"{prefix}.{why}")
    series = content.get("series")
    if not isinstance(series, list) or not 1 <= len(series) <= 12:
        errors.append(f"{prefix}.series must be a list of 1-12 series")
        return
    categories = content.get("categories")
    if categories is not None and (not isinstance(categories, list) or len(categories) > 500
                                   or not all(_is_json_scalar(c) for c in categories)):
        errors.append(f"{prefix}.categories must be a list of up to 500 labels")
        return
    for optional in ("x_label", "y_label", "value_label"):
        if optional in content and not isinstance(content[optional], str):
            errors.append(f"{prefix}.{optional} must be a string")
    for i, s in enumerate(series):
        where = f"{prefix}.series[{i}]"
        if not isinstance(s, dict) or not isinstance(s.get("name"), str):
            errors.append(f"{where} needs a name")
            continue
        if kind == "scatter":
            points = s.get("points")
            if (not isinstance(points, list) or not 1 <= len(points) <= 1000
                    or not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_number(v) for v in p)
                               for p in points)):
                errors.append(f"{where}.points must be a list of [x, y] number pairs")
            continue
        data = s.get("data")
        if not isinstance(data, list) or not 1 <= len(data) <= 1000 or not all(_is_number(v) for v in data):
            errors.append(f"{where}.data must be a list of {1}-{1000} numbers")
            continue
        if categories is not None and len(data) != len(categories):
            errors.append(f"{where}.data has {len(data)} values but there are {len(categories)} categories")
    if kind in ("pie", "donut") and len(series) != 1:
        errors.append(f"{prefix}: a {kind} chart takes exactly one series")
    if kind in ("pie", "donut") and categories is None:
        errors.append(f"{prefix}: a {kind} chart needs categories to name its slices")


def _check_table(content, errors, prefix="content"):
    columns, rows = content.get("columns"), content.get("rows")
    if not isinstance(columns, list) or not 1 <= len(columns) <= 24:
        errors.append(f"{prefix}.columns must be a list of 1-24 columns")
        return
    for i, col in enumerate(columns):
        if not isinstance(col, dict) or not isinstance(col.get("key"), str) or not isinstance(col.get("label"), str):
            errors.append(f"{prefix}.columns[{i}] needs a string key and label")
    keys = [c["key"] for c in columns if isinstance(c, dict) and isinstance(c.get("key"), str)]
    if len(set(keys)) != len(keys):
        errors.append(f"{prefix}.columns keys must be unique")
    if not isinstance(rows, list) or len(rows) > 2000:
        errors.append(f"{prefix}.rows must be a list of up to 2000 rows")
        return
    for i, row in enumerate(rows[:2001]):
        if isinstance(row, dict):
            values = list(row.values())
        elif isinstance(row, list):
            values = row
            if len(row) != len(columns):
                errors.append(f"{prefix}.rows[{i}] has {len(row)} cells for {len(columns)} columns")
                continue
        else:
            errors.append(f"{prefix}.rows[{i}] must be a list or an object")
            continue
        if not all(_is_json_scalar(v) for v in values):
            errors.append(f"{prefix}.rows[{i}] cells must be strings, numbers, booleans or null")


_FIELD_KINDS = ("text", "number", "email", "date", "select", "radio", "checkbox", "slider", "textarea")


def _check_form(content, errors):
    fields = content.get("fields")
    if not isinstance(fields, list) or not 1 <= len(fields) <= 40:
        errors.append("content.fields must be a list of 1-40 fields")
        return
    seen = set()
    for i, f in enumerate(fields):
        where = f"content.fields[{i}]"
        if not isinstance(f, dict) or not isinstance(f.get("key"), str) or not isinstance(f.get("label"), str):
            errors.append(f"{where} needs a string key and label")
            continue
        if f["key"] in seen:
            errors.append(f"{where}: duplicate key {f['key']!r}")
        seen.add(f["key"])
        kind = f.get("kind", "text")
        if kind not in _FIELD_KINDS:
            errors.append(f"{where}.kind must be one of {', '.join(_FIELD_KINDS)}")
        if kind in ("select", "radio") and (not isinstance(f.get("options"), list)
                                            or not 1 <= len(f["options"]) <= 100
                                            or not all(isinstance(o, str) for o in f["options"])):
            errors.append(f"{where}.options must be 1-100 strings for a {kind}")
        for bound in ("min", "max", "step"):
            if bound in f and not _is_number(f[bound]):
                errors.append(f"{where}.{bound} must be a number")
    for optional in ("submit_label", "result_title", "result_template"):
        if optional in content and not isinstance(content[optional], str):
            errors.append(f"content.{optional} must be a string")


def _validate_expression(expr, variables) -> str | None:
    """Expressions are arithmetic over named inputs; the chat UI evaluates them with its own
    parser, never eval(). Anything that is not a number, an operator, a known function, a
    constant, or an input name is rejected here -- and so is a legal token in an illegal
    place ("x ** 2" reads as two fine operators side by side to a pure tokenizer)."""
    if not isinstance(expr, str) or not 1 <= len(expr) <= 500:
        return "expression must be a short string"
    pos, balance, expect_operand, calls = 0, 0, True, []
    while pos < len(expr):
        m = _EXPR_TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            return f"expression has something unexpected at {expr[pos:pos + 12]!r}"
        pos = m.end()
        if m.lastgroup == "num":
            if not expect_operand:
                return "expression has two values in a row"
            expect_operand = False
        elif m.lastgroup == "ident":
            if not expect_operand:
                return "expression has two values in a row"
            name = m.group("ident")
            if expr[pos:].lstrip().startswith("("):
                if name not in _EXPR_FUNCS:
                    return f"expression calls {name!r}, which is not a function it can use"
                calls.append(balance)       # the "(" itself is checked next round
            elif name not in variables and name not in _EXPR_CONSTS:
                return f"expression names {name!r}, which is not an input or a constant"
            else:
                expect_operand = False
        elif m.group("op") == "(":
            if not expect_operand:          # a group or call opens only where a value belongs
                return "expression has ( where an operator belongs"
            balance += 1
        elif m.group("op") == ")":
            balance -= 1
            if balance < 0:
                return "expression closes a parenthesis it never opened"
            if expect_operand and (not calls or calls[-1] != balance):
                return "expression closes a parenthesis with nothing inside"
            if calls and calls[-1] == balance:
                calls.pop()
            expect_operand = False
        elif m.group("op") == ",":
            if expect_operand or not calls:
                return "expression has a comma outside a function call"
            expect_operand = True
        elif expect_operand and m.group("op") in "+-":
            continue                        # unary sign: -(x + 1), +price
        elif expect_operand:
            return "expression has an operator where a value belongs"
        else:
            expect_operand = True
    if expect_operand:
        return "expression ends before its last value"
    if balance:
        return "expression leaves a parenthesis open"
    return None


def _check_calculator(content, errors):
    inputs, outputs = content.get("inputs"), content.get("outputs")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 30:
        errors.append("content.inputs must be a list of 1-30 inputs")
        return
    variables = set()
    for i, f in enumerate(inputs):
        where = f"content.inputs[{i}]"
        if not isinstance(f, dict) or not isinstance(f.get("key"), str) or not isinstance(f.get("label"), str):
            errors.append(f"{where} needs a string key and label")
            continue
        kind = f.get("kind", "number")
        if kind == "select":
            if not isinstance(f.get("options"), list) or not f["options"]:
                errors.append(f"{where} of kind select needs options")
        elif kind not in ("number", "slider"):
            errors.append(f"{where}.kind must be number, slider or select")
        if kind == "slider" and not (_is_number(f.get("min")) and _is_number(f.get("max"))):
            errors.append(f"{where} of kind slider needs numeric min and max")
        if "default" in f and not _is_json_scalar(f["default"]):
            errors.append(f"{where}.default must be a scalar")
        variables.add(f["key"])
    if not isinstance(outputs, list) or not 1 <= len(outputs) <= 30:
        errors.append("content.outputs must be a list of 1-30 outputs")
        return
    for i, o in enumerate(outputs):
        where = f"content.outputs[{i}]"
        if not isinstance(o, dict) or not isinstance(o.get("label"), str):
            errors.append(f"{where} needs a label")
            continue
        why = _validate_expression(o.get("expression"), variables)
        if why:
            errors.append(f"{where}: {why}")


def _check_diagram(content, errors):
    nodes, edges = content.get("nodes"), content.get("edges")
    if content.get("direction", "TB") not in ("TB", "LR"):
        errors.append("content.direction must be TB or LR")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 80:
        errors.append("content.nodes must be a list of 1-80 nodes")
        return
    ids = set()
    for i, n in enumerate(nodes):
        if not isinstance(n, dict) or not isinstance(n.get("id"), str) or not isinstance(n.get("label"), str):
            errors.append(f"content.nodes[{i}] needs a string id and label")
            continue
        if n["id"] in ids:
            errors.append(f"content.nodes[{i}]: duplicate id {n['id']!r}")
        ids.add(n["id"])
        if n.get("shape", "box") not in ("box", "pill", "diamond", "circle"):
            errors.append(f"content.nodes[{i}].shape must be box, pill, diamond or circle")
    if edges is None:
        return
    if not isinstance(edges, list) or len(edges) > 160:
        errors.append("content.edges must be a list of up to 160 edges")
        return
    for i, e in enumerate(edges):
        if not isinstance(e, dict) or e.get("from") not in ids or e.get("to") not in ids:
            errors.append(f"content.edges[{i}] must point from and to node ids")


def _check_dashboard(content, errors):
    panels = content.get("panels")
    if not isinstance(panels, list) or not 1 <= len(panels) <= 24:
        errors.append("content.panels must be a list of 1-24 panels")
        return
    layout = content.get("layout")
    if layout is not None and (not isinstance(layout, dict)
                               or (layout.get("columns") is not None and not (type(layout.get("columns")) is int
                                                                              and 1 <= layout["columns"] <= 4))
                               or (layout.get("rows") is not None and not (type(layout.get("rows")) is int
                                                                           and 1 <= layout["rows"] <= 8))):
        errors.append("content.layout may set columns 1-4 and rows 1-8")
    for i, panel in enumerate(panels):
        where = f"content.panels[{i}]"
        if not isinstance(panel, dict):
            errors.append(f"{where} must be an object")
            continue
        kind = panel.get("type")
        inner = panel.get("content")
        if not isinstance(panel.get("title", ""), str):
            errors.append(f"{where}.title must be a string")
        if kind == "stat":
            if not isinstance(inner, dict) or not _is_json_scalar(inner.get("value")):
                errors.append(f"{where} (stat) needs content.value")
            elif isinstance(inner.get("value"), str) and len(inner["value"]) > 60:
                errors.append(f"{where} (stat) values must be short")
        elif kind == "text":
            if not isinstance(inner, dict) or not isinstance(inner.get("markdown"), str) or len(inner["markdown"]) > 4000:
                errors.append(f"{where} (text) needs content.markdown under 4000 characters")
        elif kind == "chart" and isinstance(inner, dict):
            _check_chart(inner, errors, prefix=f"{where}.content")
        elif kind == "table" and isinstance(inner, dict):
            _check_table(inner, errors, prefix=f"{where}.content")
        elif kind not in ("chart", "table"):
            errors.append(f"{where}.type must be stat, text, chart or table")


def check(content_type, content) -> list[str]:
    """The per-type checks. Returns the list of problems (empty means the content is sound)."""
    errors: list[str] = []
    if content_type == "html":
        if not isinstance(content, str) or not content.strip():
            errors.append("content must be the HTML document, as a string")
        elif len(content) > MAX_HTML:
            errors.append(f"the HTML document is over {MAX_HTML} characters")
        else:
            found = _HTML_FORBIDDEN.search(content)
            if found:
                errors.append("artifacts must be self-contained and offline: no external URLs, network calls, "
                              "frames, media from URLs, or browser storage (matched " + found.group(0).strip()[:40] + ")")
    elif content_type == "chart":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_chart(content, errors)
    elif content_type == "table":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_table(content, errors)
    elif content_type == "form":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_form(content, errors)
    elif content_type == "calculator":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_calculator(content, errors)
    elif content_type == "dashboard":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_dashboard(content, errors)
    elif content_type == "diagram":
        if not isinstance(content, dict):
            errors.append("content must be an object")
        else:
            _check_diagram(content, errors)
    elif content_type == "document":
        if (not isinstance(content, dict) or content.get("format") != "markdown"
                or not isinstance(content.get("markdown"), str) or not content["markdown"].strip()):
            errors.append("content must be {'format': 'markdown', 'markdown': '...'}")
        elif len(content["markdown"]) > 50_000:
            errors.append("document markdown is over 50000 characters")
    return errors


def validate(artifact) -> list[str]:
    """The allowlist every artifact must pass. Returns a list of problems; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(artifact, dict):
        return ["an artifact is a JSON object"]
    if artifact.get("version") != SCHEMA_VERSION or type(artifact.get("version")) is not int:
        errors.append(f"version must be the integer {SCHEMA_VERSION}")
    ident = artifact.get("id")
    if not isinstance(ident, str) or not ID_RE.match(ident):
        errors.append("id must be a lowercase slug like 'sales-dashboard' (2-48 chars: a-z 0-9 -)")
    revision = artifact.get("revision", 1)
    if type(revision) is not int or not 1 <= revision <= 100_000:
        errors.append("revision must be an integer starting at 1")
    kind = artifact.get("type")
    if kind not in TYPES:
        errors.append(f"type must be one of {', '.join(TYPES)}")
    title = artifact.get("title")
    if not isinstance(title, str) or not title.strip() or len(title) > MAX_TITLE_CHARS:
        errors.append(f"title must be a non-empty string of at most {MAX_TITLE_CHARS} characters")
    description = artifact.get("description")
    if description is not None and (not isinstance(description, str) or len(description) > MAX_DESCRIPTION_CHARS):
        errors.append(f"description must be a string of at most {MAX_DESCRIPTION_CHARS} characters")
    dependencies = artifact.get("dependencies", [])
    if dependencies != []:
        errors.append("dependencies must be []: artifacts run fully offline and cannot load anything external")
    why = _check_json_tree(artifact.get("state", {}))
    if why:
        errors.append(why)
    if "content" not in artifact:
        errors.append("an artifact needs content")
    elif kind in TYPES:
        errors.extend(check(kind, artifact["content"]))
    return errors


def normalize(artifact: dict) -> dict:
    """Fill the defaults so renderers never guess. Does not copy: callers pass freshly parsed JSON."""
    artifact.setdefault("revision", 1)
    artifact.setdefault("description", "")
    artifact.setdefault("dependencies", [])
    if artifact.get("state") is None:
        artifact.pop("state", None)
    return artifact


def parse_block(raw_json: str) -> tuple[dict | None, list[str]]:
    """(artifact, errors): parse one block's JSON body and validate it against the schema."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as e:
        return None, [f"the artifact is not valid JSON ({e.msg} at line {e.lineno})"]
    problems = validate(parsed)
    if problems:
        return None, problems
    return normalize(parsed), []


_OPEN_RE = re.compile(r"```[ \t]*common-artifact[ \t]*\r?\n", re.IGNORECASE)
# Mid-stream the close must include its line break: without it, a buffer ending exactly at
# ``` would close the block early and leak the fence's real trailing newline into the prose.
# A fence at the very end of the text is closed in finish() by _CLOSE_EOF_RE instead.
_CLOSE_RE = re.compile(r"\r?\n[ \t]*```[ \t]*\r?\n")
_CLOSE_EOF_RE = re.compile(r"\r?\n[ \t]*```[ \t]*$")
_OPEN_CORE = "```common-artifact"


def _hold_back(buf: str) -> int:
    """How much of buf's tail could still grow into an opening fence. Streaming pieces can split
    the fence anywhere, so text is only released once it provably is not a fence prefix."""
    tail = buf[-(len(_OPEN_CORE) + 1):].lower()
    for width in range(min(len(_OPEN_CORE), len(buf)), 0, -1):
        if _OPEN_CORE.startswith(tail[-width:]):
            return width
    return 0


class ArtifactParser:
    """Turns decoded text pieces into a stream of events:

        ("text", str)                 prose to show the user, in order
        ("artifact", dict)            a complete, validated, normalized artifact
        ("artifact_error", dict)      a finished block that failed to parse or validate:
                                      {"errors": [...], "raw": "<the block, capped>"}

    feed() returns the events each piece produced; finish() releases whatever is left.
    An unterminated block becomes plain text at finish() -- the stream can never be
    corrupted by a fence the model half-wrote, only degraded into visible text.
    """

    def __init__(self):
        self._buf = ""
        self._in_block = False
        self._pre = ""            # prose just before a fence, held until the block resolves
        self._opened_with = ""   # the fence exactly as written, so degradation restores it verbatim
        self.done = False

    def _flush_open(self) -> str:
        """Everything held while a block was open, back as ordinary text."""
        text = self._pre + self._opened_with + self._buf
        self._pre, self._opened_with, self._buf, self._in_block = "", "", "", False
        return text

    def feed(self, piece: str) -> list[tuple]:
        self._buf += piece
        events: list[tuple] = []
        while True:
            if not self._in_block:
                opened = _OPEN_RE.search(self._buf)
                if opened is None:
                    keep = _hold_back(self._buf)
                    emit = self._buf[:len(self._buf) - keep] if keep else self._buf
                    if emit:
                        events.append(("text", emit))
                    self._buf = self._buf[len(emit):]
                    return events
                # What came before the fence is not released yet: if the block never closes,
                # the whole thing is handed back as one piece of undamaged text at finish().
                self._pre = self._buf[:opened.start()]
                self._opened_with = self._buf[opened.start():opened.end()]
                self._buf = self._buf[opened.end():]
                self._in_block = True
            else:
                closed = _CLOSE_RE.search(self._buf)
                if closed is None:
                    if len(self._buf) > MAX_ARTIFACT_CHARS:
                        events.append(("text", self._flush_open()))   # put back what fed it
                        continue
                    return events
                raw, self._buf = self._buf[:closed.start()], self._buf[closed.end():]
                self._in_block = False
                if self._pre:
                    events.append(("text", self._pre))
                    self._pre, self._opened_with = "", ""
                artifact, errors = parse_block(raw.strip())
                if artifact is not None:
                    events.append(("artifact", artifact))
                else:
                    events.append(("artifact_error", {"errors": errors, "raw": raw.strip()[:4000]}))

    def finish(self) -> list[tuple]:
        if self.done:
            return []
        self.done = True
        if self._in_block:
            closed = _CLOSE_EOF_RE.search(self._buf)   # the stream may end right on the fence
            if closed is None:
                return [("text", self._flush_open())]  # an open block keeps its fence, as text
            raw = self._buf[:closed.start()]
            events = [("text", self._pre)] if self._pre else []
            artifact, errors = parse_block(raw.strip())
            events.append(("artifact", artifact) if artifact is not None
                          else ("artifact_error", {"errors": errors, "raw": raw.strip()[:4000]}))
            self._pre, self._opened_with, self._buf, self._in_block = "", "", "", False
            return events
        if not self._buf:
            return []
        text, self._buf = self._buf, ""
        return [("text", text)]


def extract(text: str) -> tuple[str, list[dict], list[dict]]:
    """Batch variant for completed strings: (prose, artifacts, errors). Used by non-streamed
    replies. Terminal clients stream, so they notice artifacts through the {"artifact": ...}
    deltas the server emits -- no client-side parser needed anywhere."""
    prose, artifacts, errors = [], [], []
    parser = ArtifactParser()
    for kind, payload in (*parser.feed(text), *parser.finish()):
        if kind == "text":
            prose.append(payload)
        elif kind == "artifact":
            artifacts.append(payload)
        else:
            errors.append(payload)
    return "".join(prose), artifacts, errors


@functools.lru_cache(maxsize=1)
def build_instructions() -> str:
    """Return the compact model-facing artifact prompt from commonnet/ARTIFACT_PROMPT.md.

    The full reference contract lives in commonnet/ARTIFACTS.md; this shorter
    prompt is what gets injected on every artifact request so smaller models
    can follow it without being overwhelmed. The prompt's examples and constants
    are still validated against validate()/check().
    """
    path = Path(__file__).with_name("ARTIFACT_PROMPT.md")
    if not path.exists():
        raise RuntimeError(f"Artifact prompt missing: {path}")
    return path.read_text(encoding="utf-8")


def build_full_instructions() -> str:
    """Return the full artifact reference document from commonnet/ARTIFACTS.md.

    This is the authoritative contract that models can be pointed to when they
    need the complete specification. It is not injected per-request.
    """
    path = Path(__file__).with_name("ARTIFACTS.md")
    if not path.exists():
        raise RuntimeError(f"Artifact instructions missing: {path}")
    return path.read_text(encoding="utf-8")


def with_instructions(messages: list[dict]) -> list[dict]:
    """The request's messages plus the artifact instructions: appended to an existing system
    message (so the caller's own system prompt survives), or introduced as a new one."""
    instructions = build_instructions()
    if messages and messages[0].get("role") == "system":
        return [{"role": "system", "content": str(messages[0].get("content", "")) + "\n\n" + instructions}, *messages[1:]]
    return [{"role": "system", "content": instructions}, *messages]
