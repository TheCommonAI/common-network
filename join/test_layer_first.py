"""`common join` defaults to the layer network; --legacy still parses for old services; they keep their recorded mode."""
import argparse
import ast
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOIN_PY = HERE / "join.py"
sys.path.insert(0, str(HERE))
import join  # noqa: E402


def ns(**kw):
    base = dict(network=None, legacy=False, model=None, lan=False, list_catalogue=False, remove_permanent=False,
                permanent=False, no_update=True, gateway="https://g.example", name="n", operator="o", cost=0.0,
                region=None, capability=None)
    base.update(kw)
    return argparse.Namespace(**base)


class ChooseMode(unittest.TestCase):
    def test_a_plain_join_is_the_layer_network_when_the_machine_can_serve_it(self):
        self.assertEqual(join.choose_mode(ns(), supported=lambda: True), "network")

    def test_a_plain_join_on_a_machine_that_cannot_stays_legacy(self):
        self.assertEqual(join.choose_mode(ns(), supported=lambda: False), "legacy")

    def test_legacy_and_anything_gateway_specific_imply_legacy(self):
        for kw in ({"legacy": True}, {"model": "qwen-x"}, {"lan": True}, {"list_catalogue": True},
                   {"remove_permanent": True}):
            with self.subTest(kw=kw):
                self.assertEqual(join.choose_mode(ns(**kw), supported=lambda: True), "legacy")

    def test_network_is_network(self):
        self.assertEqual(join.choose_mode(ns(network=""), supported=lambda: False), "network")
        self.assertEqual(join.choose_mode(ns(network="https://x.example"), supported=lambda: True), "network")

    def test_a_service_installed_before_the_change_keeps_running_legacy(self):
        # Such a service always carried --model; it never saw --legacy.
        self.assertEqual(join.choose_mode(ns(model="qwen-x", permanent=False), supported=lambda: True), "legacy")


class ServiceKeepsItsMode(unittest.TestCase):
    def test_a_legacy_service_records_legacy_and_its_model(self):
        argv = join._service_argv(ns(model="qwen-x", lan=True, region="au"))
        self.assertIn("--legacy", argv)
        self.assertEqual(argv[argv.index("--model") + 1], "qwen-x")
        self.assertNotIn("--network", " ".join(argv))

    def test_a_network_service_records_network_and_no_gateway_model(self):
        argv = join._service_argv(ns(network=""))
        self.assertEqual(argv[-1], "--network")
        for flag in ("--model", "--gateway", "--legacy"):
            self.assertNotIn(flag, argv)
        argv = join._service_argv(ns(network="https://x.example", no_update=True))
        self.assertEqual(argv[-1], "--network=https://x.example")
        self.assertNotIn("--auto-direct", argv)

    def test_the_recorded_command_line_parses_back_to_the_same_mode(self):
        self.assertEqual(join.choose_mode(ns(legacy=True, model="qwen-x"), supported=lambda: True), "legacy")
        self.assertEqual(join.choose_mode(ns(network=""), supported=lambda: False), "network")


class ModelNames(unittest.TestCase):
    def test_a_network_model_name_in_model_is_the_network(self):
        args = ns(model="bonsai-8b")
        join.model_names_a_network(args)
        self.assertEqual((args.network, args.model), ("bonsai-8b", None))
        self.assertEqual(join.choose_mode(args, supported=lambda: False), "network")

    def test_the_same_name_in_model_and_network_is_accepted(self):
        args = ns(model="bonsai-2-9b", network="bonsai-2-9b")
        join.model_names_a_network(args)
        self.assertEqual((args.network, args.model), ("bonsai-2-9b", None))

    def test_a_different_network_in_network_is_refused(self):
        with self.assertRaises(ValueError):
            join.model_names_a_network(ns(model="bonsai-8b", network="https://x.example"))

    def test_a_catalogue_id_stays_a_model_for_the_legacy_path(self):
        args = ns(model="qwen-x")
        join.model_names_a_network(args)
        self.assertEqual((args.network, args.model), (None, "qwen-x"))
        self.assertEqual(join.choose_mode(args, supported=lambda: True), "legacy")

    def test_the_names_are_the_networks_commonnet_knows(self):
        tree = ast.parse((HERE.parent / "commonnet" / "node.py").read_text())
        table = next(node.value for node in tree.body
                     if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "NETWORK_MODELS" for t in node.targets))
        self.assertEqual(set(join.NETWORK_MODEL_NAMES), set(ast.literal_eval(table)))


class ServiceForAnotherNetwork(unittest.TestCase):
    def test_a_service_records_the_network_it_was_given_by_model(self):
        argv = join._service_argv(ns(network="bonsai-8b"))
        self.assertEqual(argv[-1], "--network=bonsai-8b")

    def test_linux_service_is_restarted_so_it_switches_to_the_new_network(self):
        from unittest import mock
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(join, "_systemd_unit_path", return_value=Path(tmp) / "common-join.service"), \
                mock.patch.object(join.subprocess, "run", side_effect=lambda cmd, **k: calls.append(cmd[2:])):
            join.install_linux_service(["python3", "join.py", "--network=bonsai-8b"])
            unit = (Path(tmp) / "common-join.service").read_text()
        self.assertIn("--network=bonsai-8b", unit)
        self.assertLess(calls.index(["enable", join.SYSTEMD_UNIT]), calls.index(["restart", join.SYSTEMD_UNIT]))
        self.assertNotIn(["enable", "--now", join.SYSTEMD_UNIT], calls)


class Notice(unittest.TestCase):
    def test_the_change_is_announced_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker, lines = Path(tmp) / "m" / "notice", []
            self.assertTrue(join.announce_layer_first(marker, lines.append))
            self.assertFalse(join.announce_layer_first(marker, lines.append))
            self.assertEqual(len(lines), 1)
            self.assertIn("common ask", lines[0])


HARNESS = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, {here!r})
    import join
    join.wait_for_waitlist_launch = lambda: None
    calls = []
    join.layer_network_supported = lambda: {supported}
    join.announce_layer_first = lambda *a, **k: calls.append("notice")
    join.run_network_member = lambda network, *a, **k: calls.append(("network", network))
    join.install_permanent = lambda args: calls.append(("service", args.network))
    class Legacy(Exception): pass
    def legacy(*a, **k): raise Legacy()
    join.read_identity = legacy
    sys.argv = ["join.py", "--no-update"] + {argv!r}
    try:
        join.main()
    except Legacy:
        calls.append("legacy")
    print(json.dumps(calls))
''')


def dispatch(argv, supported=True):
    out = subprocess.run([sys.executable, "-c", HARNESS.format(here=str(HERE), argv=argv, supported=supported)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


class Dispatch(unittest.TestCase):
    def test_direct_launcher_stays_foreground_for_existing_services(self):
        self.assertEqual(dispatch([]), [["network", None]])

    def test_foreground_keeps_the_layer_network_in_the_terminal(self):
        self.assertEqual(dispatch(["--foreground"]), [["network", None]])

    def test_legacy_flag_goes_to_the_gateway_path(self):
        self.assertEqual(dispatch(["--legacy"]), ["legacy"])

    def test_model_implies_legacy(self):
        self.assertEqual(dispatch(["--model", "qwen-x"]), ["legacy"])

    def test_model_naming_a_network_joins_that_network(self):
        self.assertEqual(dispatch(["--model", "bonsai-8b"]), [["network", "bonsai-8b"]])

    def test_permanent_with_a_network_model_installs_that_network(self):
        self.assertEqual(dispatch(["--permanent", "--model", "bonsai-27b"]), [["service", "bonsai-27b"]])

    def test_plain_join_on_an_unsupported_machine_explains_and_exits(self):
        # the legacy gateway is retired, so a machine the layer network cannot use at all is told so rather than
        # sent there (a CPU-only machine is not one of them: it serves on its CPU)
        out = subprocess.run([sys.executable, "-c", HARNESS.format(here=str(HERE), argv=[], supported=False)],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 1)
        self.assertIn("macOS, Windows or Linux", out.stderr)
        self.assertNotIn("no CPU-only mode", out.stderr)
        self.assertNotIn("Traceback", out.stderr)

    def test_explicit_network_has_no_notice(self):
        self.assertEqual(dispatch(["--network", "https://x.example"]), [["network", "https://x.example"]])

    def test_permanent_installs_a_service_in_the_mode_it_would_run(self):
        self.assertEqual(dispatch(["--permanent"]), [["service", ""]])
        self.assertEqual(dispatch(["--permanent", "--legacy"]), ["legacy"])  # legacy path installs after resolving a model


class RetiredGateway(unittest.TestCase):
    def test_gateway_410_is_a_clear_message_not_a_traceback(self):
        import urllib.error
        from unittest import mock
        import join

        err = urllib.error.HTTPError("http://x/assign", 410, "Gone", {}, None)
        with mock.patch.object(join, "http_json", side_effect=err), self.assertRaises(SystemExit):
            join.gateway_json("POST", "http://x/assign", body={})


if __name__ == "__main__":
    unittest.main()
