"""Artifacts: the schema, the streaming parser, and the server integration (no models, no network)."""
import http.client
import json
import re
import threading
import unittest
from pathlib import Path

from commonnet import artifacts
from commonnet.artifacts import ArtifactParser, build_full_instructions, build_instructions, extract, parse_block, validate, with_instructions
from commonnet.serve import make_server


def artifact(**over):
    base = {"version": 1, "id": "demo-chart", "revision": 1, "type": "chart",
            "title": "A demo", "description": "", "dependencies": [],
            "content": {"kind": "bar", "categories": ["a", "b"], "series": [{"name": "s", "data": [1, 2]}]}}
    base.update(over)
    return base


def block(obj, fence="common-artifact") -> str:
    body = obj if isinstance(obj, str) else json.dumps(obj)
    return f"```{fence}\n{body}\n```\n"


class ValidateTests(unittest.TestCase):
    def test_a_sound_chart_passes(self):
        self.assertEqual(validate(artifact()), [])

    def test_every_type_has_a_valid_example(self):
        examples = {
            "chart": {"kind": "line", "categories": ["x"], "series": [{"name": "s", "data": [1.5]}]},
            "table": {"columns": [{"key": "n", "label": "Name"}], "rows": [["a"], [42]]},
            "form": {"fields": [{"key": "when", "label": "When", "kind": "date", "required": True}]},
            "calculator": {"inputs": [{"key": "price", "label": "Price", "kind": "number", "default": 10}],
                           "outputs": [{"label": "With tax", "expression": "price * 1.1"}]},
            "dashboard": {"panels": [{"type": "stat", "content": {"value": "42", "label": "answers"}},
                                     {"type": "text", "content": {"markdown": "hello"}},
                                     {"type": "chart", "content": {"kind": "pie", "categories": ["a"],
                                                                   "series": [{"name": "s", "data": [1]}]}}]},
            "diagram": {"direction": "LR", "nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
                        "edges": [{"from": "a", "to": "b", "label": "next"}]},
            "document": {"format": "markdown", "markdown": "# hi"},
        }
        for kind, content in examples.items():
            with self.subTest(type=kind):
                self.assertEqual(validate(artifact(type=kind, content=content)), [])

    def test_envelope_fields_are_checked(self):
        for patch, needle in [({"version": 2}, "version"), ({"version": "1"}, "version"),
                              ({"id": "Has Spaces"}, "id"), ({"id": "x"}, "id"),
                              ({"revision": 0}, "revision"), ({"type": "video"}, "type"),
                              ({"title": ""}, "title"), ({"title": "t" * 151}, "title"),
                              ({"description": 3}, "description"),
                              ({"dependencies": ["https://cdn.example.com/x.js"]}, "dependencies"),
                              ({"state": {"a": {"b": {"c": {"d": {"e": {"f": {"g": 1}}}}}}}}, "state")]:
            with self.subTest(patch=patch):
                errors = validate(artifact(**patch))
                self.assertTrue(any(needle in e for e in errors), errors)

    def test_html_type_is_rejected(self):
        for bad in ["<!doctype html><p>hi</p>",
                    "<script src='https://evil.example/x.js'></script>",
                    "<p>plain text</p>"]:
            with self.subTest(bad=bad[:40]):
                errors = validate(artifact(type="html", content=bad))
                self.assertTrue(errors, bad)
                self.assertTrue(any("html" in e.lower() or "type" in e.lower() for e in errors))

    def test_charts_are_shaped(self):
        mismatch = artifact(content={"kind": "bar", "categories": ["a", "b", "c"],
                                     "series": [{"name": "s", "data": [1, 2]}]})
        self.assertIn("3 categories", "; ".join(validate(mismatch)))
        pie2 = artifact(content={"kind": "pie", "categories": ["a"],
                                 "series": [{"name": "s", "data": [1]}, {"name": "t", "data": [2]}]})
        self.assertIn("exactly one series", "; ".join(validate(pie2)))
        bad_scatter = artifact(content={"kind": "scatter", "series": [{"name": "s", "points": [[1, "x"]]}]})
        self.assertTrue(validate(bad_scatter))
        bad_color = artifact(content={"kind": "bar", "categories": ["a"], "colors": ["red"],
                                      "series": [{"name": "s", "data": [1]}]})
        self.assertIn("hex", "; ".join(validate(bad_color)))

    def test_calculator_expressions_keep_to_arithmetic(self):
        calc = lambda expr: artifact(type="calculator",
                                     content={"inputs": [{"key": "x", "label": "X", "kind": "number"}],
                                              "outputs": [{"label": "y", "expression": expr}]})
        self.assertEqual(validate(calc("x * 2 + sqrt(x)")), [])
        self.assertTrue(any("not an input" in e for e in validate(calc("y + 1"))))
        self.assertTrue(validate(calc("x; while(1){}")))
        self.assertTrue(validate(calc("(x + 1")))
        self.assertTrue(validate(calc("x ** 2")))

    def test_diagram_edges_must_resolve(self):
        d = artifact(type="diagram", content={"nodes": [{"id": "a", "label": "A"}],
                                              "edges": [{"from": "a", "to": "ghost"}]})
        self.assertTrue(any("node ids" in e for e in validate(d)))

    def test_dashboard_panels_are_checked_recursively(self):
        d = artifact(type="dashboard", content={"panels": [
            {"type": "chart", "content": {"kind": "nope"}}]})
        self.assertTrue(any("panels[0]" in e for e in validate(d)))

    def test_parse_block_splits_json_errors_from_schema_errors(self):
        _, errors = parse_block("{not json")
        self.assertIn("not valid JSON", errors[0])
        _, errors = parse_block(json.dumps(artifact(type=42)))
        self.assertTrue(any("type" in e for e in errors))
        parsed, errors = parse_block(json.dumps(artifact()))
        self.assertEqual(errors, [])
        self.assertEqual(parsed["id"], "demo-chart")


class ParserTests(unittest.TestCase):
    def run_parser(self, pieces):
        parser, events = ArtifactParser(), []
        for piece in pieces:
            events.extend(parser.feed(piece))
        events.extend(parser.finish())
        return events

    def test_prose_flows_through_unchanged(self):
        text = "Just words, *no* artifact here.\n```python\nprint('hi')\n```\n"
        events = self.run_parser([text])
        self.assertEqual(events, [("text", text)])

    def test_a_block_between_prose(self):
        text = "Look:\n" + block(artifact()) + "done."
        events = self.run_parser([text])
        self.assertEqual([e[0] for e in events], ["text", "artifact", "text"])
        self.assertEqual(events[0][1], "Look:\n")
        self.assertEqual(events[1][1]["type"], "chart")
        self.assertEqual(events[1][1]["revision"], 1)      # defaults filled
        self.assertEqual(events[2][1], "done.")

    def test_splitting_at_every_byte_boundary_gives_the_same_events(self):
        text = "pre " + block(artifact()) + " mid " + block(artifact(id="second-one", type="table", content={
            "columns": [{"key": "a", "label": "A"}], "rows": [[1]]})) + " post"
        whole = self.run_parser([text])
        self.assertEqual([e[0] for e in whole], ["text", "artifact", "text", "artifact", "text"])
        for at in range(len(text)):
            pieces = [text[:at], text[at:]]
            with self.subTest(split=at):
                events = self.run_parser(pieces)
                texts = "".join(p for kind, p in events if kind == "text")
                self.assertEqual(texts, "pre  mid  post")
                arts = [p for kind, p in events if kind == "artifact"]
                self.assertEqual([a["id"] for a in arts], ["demo-chart", "second-one"])

    def test_chunked_one_character_at_a_time(self):
        text = "x\n" + block(artifact(id="char-by-char", type="document",
                                       content={"format": "markdown", "markdown": "hi"}))
        events = self.run_parser(list(text))
        self.assertEqual("".join(p for k, p in events if k == "text"), "x\n")
        self.assertEqual([p["id"] for k, p in events if k == "artifact"], ["char-by-char"])

    def test_an_unterminated_block_degrades_to_text(self):
        text = "before\n" + "```common-artifact\n" + json.dumps(artifact())[:60]
        events = self.run_parser([text])
        self.assertEqual([e[0] for e in events], ["text"])
        self.assertTrue(events[0][1].endswith(text[len("before\n"):]))

    def test_an_oversized_block_is_flushed_as_text(self):
        text = "```common-artifact\n" + " " * (artifacts.MAX_ARTIFACT_CHARS + 10)
        events = self.run_parser([text])
        joined = "".join(p for k, p in events if k == "text")
        self.assertIn("```common-artifact", joined)
        self.assertFalse(any(k == "artifact" for k, _ in events))

    def test_invalid_blocks_become_artifact_errors_not_text_loss(self):
        events = self.run_parser(["t\n" + block("{nope") + "after"])
        self.assertEqual([e[0] for e in events], ["text", "artifact_error", "text"])
        self.assertIn("not valid JSON", events[1][1]["errors"][0])
        self.assertIn("nope", events[1][1]["raw"])

        events = self.run_parser([block(artifact(type="submarine"))])
        self.assertEqual([e[0] for e in events], ["artifact_error"])

    def test_the_fence_is_case_tolerant_and_crlf_tolerant(self):
        events = self.run_parser(["```  Common-Artifact \r\n" + json.dumps(artifact()) + "\r\n```\r\n"])
        self.assertEqual([e[0] for e in events], ["artifact"])

    def test_finish_is_idempotent(self):
        parser = ArtifactParser()
        events = parser.feed("a `")
        self.assertEqual(events, [("text", "a ")])      # the backtick could still grow into a fence
        self.assertEqual(parser.finish(), [("text", "`")])
        self.assertEqual(parser.finish(), [])

    def test_extract_for_completed_text(self):
        text = "a\n" + block(artifact()) + "b\n" + block("{bad") + "c"
        prose, good, errors = extract(text)
        self.assertEqual((prose, len(good), len(errors)), ("a\nb\nc", 1, 1))


class InstructionTests(unittest.TestCase):
    def test_the_instructions_describe_the_contract(self):
        text = build_instructions().lower()
        for needle in ("```common-artifact", '"version": 1', "chart", "table", "form", "calculator",
                       "dashboard", "diagram", "document", "offline", "revision", "state",
                       "evolution"):
            self.assertIn(needle, text)

    def test_instructions_join_or_start_the_system_message(self):
        mine = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}]
        out = with_instructions(mine)
        self.assertEqual(out[0]["role"], "system")
        self.assertIn("Be terse.", out[0]["content"])
        self.assertIn("common-artifact", out[0]["content"])
        self.assertEqual(len(out), 2)
        out = with_instructions([{"role": "user", "content": "hi"}])
        self.assertEqual((out[0]["role"], out[1]["content"]), ("system", "hi"))

    def test_artifact_instructions_file_exists_and_is_non_empty(self):
        path = Path(artifacts.__file__).with_name("ARTIFACTS.md")
        self.assertTrue(path.exists(), f"Missing {path}")
        self.assertGreater(path.stat().st_size, 0)

    def test_artifact_prompt_file_exists_and_is_non_empty(self):
        path = Path(artifacts.__file__).with_name("ARTIFACT_PROMPT.md")
        self.assertTrue(path.exists(), f"Missing {path}")
        self.assertGreater(path.stat().st_size, 0)

    def test_build_instructions_returns_prompt_contents(self):
        path = Path(artifacts.__file__).with_name("ARTIFACT_PROMPT.md")
        expected = path.read_text(encoding="utf-8")
        self.assertEqual(build_instructions(), expected)

    def test_build_full_instructions_returns_reference_contents(self):
        path = Path(artifacts.__file__).with_name("ARTIFACTS.md")
        expected = path.read_text(encoding="utf-8")
        self.assertEqual(build_full_instructions(), expected)

    def test_instructions_match_current_schema_constants(self):
        text = build_instructions()
        self.assertIn(f'"version": {artifacts.SCHEMA_VERSION}', text)
        for t in artifacts.TYPES:
            self.assertIn(t, text)
        self.assertIn("96,000", text)
        self.assertIn("150", text)
        self.assertIn("800", text)
        self.assertIn("offline", text.lower())
        self.assertIn("evolution", text.lower())
        self.assertIn("state", text)

    def test_examples_in_instructions_are_valid(self):
        text = build_instructions()
        examples = re.findall(r"```common-artifact\s*\n(.*?)\n```", text, re.DOTALL)
        self.assertGreater(len(examples), 0)
        for raw in examples:
            with self.subTest(raw=raw[:80]):
                artifact, errors = parse_block(raw.strip())
                self.assertIsNotNone(artifact, errors)
                self.assertEqual(errors, [])

    def test_examples_in_full_instructions_are_valid(self):
        text = build_full_instructions()
        examples = re.findall(r"```common-artifact\s*\n(.*?)\n```", text, re.DOTALL)
        self.assertGreater(len(examples), 0)
        for raw in examples:
            with self.subTest(raw=raw[:80]):
                artifact, errors = parse_block(raw.strip())
                self.assertIsNotNone(artifact, errors)
                self.assertEqual(errors, [])

    def test_artifact_prompt_is_shorter_than_reference(self):
        prompt_len = len(build_instructions())
        ref_len = len(build_full_instructions())
        self.assertLess(prompt_len, ref_len)
        self.assertLess(prompt_len, 8000)

    def test_artifact_schema_file_matches_python_constants(self):
        schema_path = Path(artifacts.__file__).with_name("artifacts_schema.json")
        self.assertTrue(schema_path.exists(), f"Missing {schema_path}")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["version"]["const"], artifacts.SCHEMA_VERSION)
        self.assertEqual(set(schema["properties"]["type"]["enum"]), set(artifacts.TYPES))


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
        self.text, self.messages = text, None
        self.last_max_tokens = None

    def encode_chat(self, messages, template_kwargs):
        self.messages = messages
        return list(range(sum(len(m["content"]) for m in messages)))

    def stream(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.last_max_tokens = max_tokens
        return FakeStream(ord(c) for c in self.text[:max_tokens])

    def health(self):
        return {"state": "up"}


class ServeArtifactTests(unittest.TestCase):
    def serve(self, text, allow_artifacts=True, max_context=100_000):
        self.backend = FakeBackend(text)
        self.server = make_server(self.backend, 0, max_context=max_context, allow_artifacts=allow_artifacts)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.server.shutdown(), self.server.server_close()))

    def request(self, path, body=None, method="POST", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = json.dumps(body).encode() if body is not None else None
        conn.request(method, path, body=data, headers=headers or {"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), payload

    def chat(self, **extra):
        body = {"messages": [{"role": "user", "content": "draw it"}], "max_tokens": 900}
        body.update(extra)
        return self.request("/v1/chat/completions", body)

    def sse_deltas(self, payload):
        events = [e[len("data: "):] for e in payload.decode().split("\n\n") if e]
        deltas, done = [], events.pop() == "[DONE]"
        self.assertTrue(done)
        return [json.loads(e)["choices"][0]["delta"] for e in events]

    REPLY = "Here you go:\n" + block(artifact()) + "hover over the bars."

    def test_an_ordinary_request_is_untouched(self):
        self.serve(self.REPLY)                      # no "artifacts": true
        status, _, payload = self.chat()
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["content"], self.REPLY[:900])
        self.assertNotIn("artifacts", message)
        self.assertEqual(len(self.backend.messages), 1)  # no system message was added

    def test_artifacts_true_instructs_and_extracts(self):
        self.serve(self.REPLY)
        status, _, payload = self.chat(artifacts=True)
        self.assertEqual(status, 200)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["content"], "Here you go:\nhover over the bars.")
        self.assertEqual([a["id"] for a in message["artifacts"]], ["demo-chart"])
        self.assertEqual(message["artifact_errors"], [])
        system, user = self.backend.messages
        self.assertEqual(system["role"], "system")
        self.assertIn("```common-artifact", system["content"])
        self.assertEqual(user["content"], "draw it")

    def test_artifact_instructions_append_to_existing_system_message(self):
        """A request that already carries a system prompt keeps it: instructions are
        appended, not replaced. This mirrors the NetworkBackend path where the caller's
        system context (persona, safety guidelines, etc.) must survive."""
        self.serve(self.REPLY)
        body = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "draw it"},
            ],
            "max_tokens": 900,
            "artifacts": True,
        }
        status, _, payload = self.request("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        system, user = self.backend.messages
        self.assertEqual(system["role"], "system")
        self.assertIn("You are a helpful assistant.", system["content"])
        self.assertIn("```common-artifact", system["content"])
        self.assertTrue(system["content"].startswith("You are a helpful assistant."))
        self.assertEqual(user["content"], "draw it")

    def test_artifact_requests_get_a_bigger_default_budget(self):
        self.serve("plain")
        body = self.chat()
        del body  # the chat() default is explicit
        self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "artifacts": True})
        self.assertEqual(self.backend.last_max_tokens, 4096)
        self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(self.backend.last_max_tokens, 256)

    def test_invalid_blocks_surface_as_errors_and_keep_their_text_out_of_prose(self):
        self.serve("before\n" + block("{nope") + "after")
        status, _, payload = self.chat(artifacts=True)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["content"], "before\nafter")
        self.assertEqual(message["artifacts"], [])
        self.assertTrue(message["artifact_errors"][0]["errors"])
        self.assertIn("nope", message["artifact_errors"][0]["raw"])

    def test_streaming_delivers_text_first_artifact_when_complete(self):
        self.serve(self.REPLY)
        status, headers, payload = self.chat(artifacts=True, stream=True)
        self.assertEqual((status, headers.get("Content-Type")), (200, "text/event-stream"))
        deltas = self.sse_deltas(payload)
        kinds = ["artifact" if "artifact" in d else "text" if d.get("content") else "other" for d in deltas]
        self.assertEqual(kinds, ["other", "text", "artifact", "text", "other"])
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Here you go:\nhover over the bars.")
        self.assertEqual(next(d["artifact"] for d in deltas if "artifact" in d)["type"], "chart")

    def test_streaming_a_half_written_fence_degrades_cleanly(self):
        text = "start\n```common-artifact\n{\"version\": 1"   # the connection ends mid-block
        self.serve(text)
        status, _, payload = self.chat(artifacts=True, stream=True)
        deltas = self.sse_deltas(payload)
        self.assertEqual("".join(d.get("content", "") for d in deltas), text)
        self.assertFalse(any("artifact" in d for d in deltas))

    def test_streaming_without_artifacts_never_parses(self):
        self.serve(self.REPLY)
        status, _, payload = self.chat(stream=True)
        deltas = self.sse_deltas(payload)
        self.assertEqual("".join(d.get("content", "") for d in deltas), self.REPLY[:900])
        self.assertFalse(any("artifact" in d or "artifact_error" in d for d in deltas))

    def test_a_disabled_server_says_so(self):
        self.serve(self.REPLY, allow_artifacts=False)
        status, _, payload = self.chat(artifacts=True)
        self.assertEqual(status, 400)
        self.assertIn("disabled", json.loads(payload)["error"]["message"])

    def test_the_chat_page_is_served_loopback_only(self):
        self.serve("x")
        status, headers, payload = self.request("/", method="GET",
                                                headers={"Host": f"127.0.0.1:{self.port}"})
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("frame-src 'none'", payload.decode())
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIn("frame-src 'none'", headers["Content-Security-Policy"])
        status, _, _ = self.request("/", method="GET", headers={"Host": "attacker.example"})
        self.assertEqual(status, 403)   # a DNS-rebinding browser must not reach the page
        status, _, payload = self.request("/v1/models", method="GET",
                                          headers={"Host": "attacker.example"})
        self.assertEqual(status, 200)   # the API itself answers any local client, as before

    def test_the_chat_page_wires_its_injected_config(self):
        """A bare `CONFIG` reference without the declaration kills the whole page at first use
        (the boot crash silently precedes every listener, so nothing ever sends). Guard both
        ends of the injection; a browser is needed to see the failure, this just keeps it fixed."""
        self.serve("x")
        status, _, payload = self.request("/", method="GET",
                                          headers={"Host": f"127.0.0.1:{self.port}"})
        page = payload.decode()
        self.assertNotIn("__COMMON_CONFIG__", page)                 # placeholder was replaced
        self.assertIn("window.COMMON_CONFIG={", page)               # ... into an object literal
        self.assertIn("const CONFIG=window.COMMON_CONFIG||{}", page)  # ... and actually read

    def test_the_chat_page_has_custom_artifact_tooltips(self):
        self.serve("x")
        _, _, payload = self.request("/", method="GET",
                                     headers={"Host": f"127.0.0.1:{self.port}"})
        page = payload.decode()
        self.assertIn('class:"artip"', page)          # styled tooltip element
        self.assertIn("function tipShow", page)         # attaches mouse followers
        self.assertIn("tooltipHtml", page)              # chart builds rich labels

    def test_the_chat_page_can_send_artifact_state_back(self):
        self.serve("x")
        _, _, payload = self.request("/", method="GET",
                                     headers={"Host": f"127.0.0.1:{self.port}"})
        page = payload.decode()
        self.assertIn("function sendArtifactState", page)
        self.assertIn("Apply to model", page)           # form/calculator action
        self.assertIn("current state:", page)           # state is sent in model context


if __name__ == "__main__":
    unittest.main()
