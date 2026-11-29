"""Native Adelaide waitlist: isolated files and mocked transport, never live installs."""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common


def status(count=0):
    return {"installations": count, "target": 40, "open": count >= 40, "eligible": True}


class NativeWaitlist(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = Path(self.directory.name)
        self.patch = mock.patch.object(common, "INSTALL_DIR", self.home)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def enrolled(self):
        (self.home / 'waitlist-installation-id').write_text('a' * 32)

    def test_normal_join_automatically_enrols_adelaide(self):
        def register():
            self.enrolled()
            return status(1)
        with mock.patch.object(common, '_waitlist_status', return_value=status(1)), mock.patch.object(common, '_register_waitlist', side_effect=register) as enrol, contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(common._waitlist_join_ready())
        enrol.assert_called_once()

    def test_unknown_launch_area_does_not_enrol(self):
        with mock.patch.object(common, '_waitlist_status', return_value={**status(), 'eligible': False}), mock.patch.object(common, '_register_waitlist') as enrol:
            self.assertFalse(common._waitlist_join_ready())
        enrol.assert_not_called()

    def test_registers_once_with_stable_id_and_never_saves_ticket(self):
        ticket = 'b' * 64
        bodies = []
        def transport(method, url, body=None, **kwargs):
            if url.endswith('/ticket'):
                return {'ticket': ticket}
            if method == 'POST':
                bodies.append(body)
                return {'ok': True, **status(1)}
            return status(1)
        with mock.patch.object(common, 'http_json', side_effect=transport):
            common._register_waitlist()
            first = (self.home / 'waitlist-installation-id').read_text()
            common._register_waitlist()
        self.assertEqual(bodies[0]['installationId'], bodies[1]['installationId'])
        self.assertEqual(first, bodies[0]['installationId'])
        self.assertTrue(common._waitlist_state()['registered'])
        self.assertNotIn(ticket, (self.home / 'waitlist.json').read_text())

    def test_installer_ticket_skips_new_ticket_request(self):
        with mock.patch.object(common, 'http_json', side_effect=[{'ok': True}, status(1)]) as transport:
            common._register_waitlist('b' * 64)
        self.assertEqual(transport.call_args_list[0].args[0], 'POST')

    def test_existing_website_install_id_is_reused(self):
        self.enrolled()
        with mock.patch.object(common, 'http_json', side_effect=[{'ok': True}, status(1)]) as transport:
            common._register_waitlist('b' * 64)
        self.assertEqual(transport.call_args_list[0].args[2]['installationId'], 'a' * 32)

    def test_closed_launch_allows_service_setup_but_still_holds_foreground_gate(self):
        self.enrolled()
        with mock.patch.object(common, 'http_json', return_value=status(39)), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(common._waitlist_join_ready(defer_launch=True))
            self.assertFalse(common._waitlist_join_ready())

    def test_non_local_chat_is_held_but_explicit_local_chat_still_works(self):
        self.enrolled()
        with mock.patch.object(common, 'http_json', return_value=status(39)), mock.patch.object(common, '_ask_layers') as layers, mock.patch.object(common, '_ask_local') as local, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                common.cmd_ask('', 'hello', None, None, False, False, False, False)
            common.cmd_ask('', 'hello', None, None, True, False, False, False)
        layers.assert_not_called()
        local.assert_called_once()

    def test_at_40_launch_is_remembered_and_future_offline_checks_do_not_relock(self):
        self.enrolled()
        with mock.patch.object(common, 'http_json', return_value=status(40)):
            self.assertTrue(common._waitlist_ready())
        self.assertTrue(common._waitlist_state()['launch_open'])
        with mock.patch.object(common, 'http_json', side_effect=AssertionError('no network needed')):
            self.assertTrue(common._waitlist_ready())

    def test_offline_before_launch_never_opens(self):
        self.enrolled()
        with mock.patch.object(common, 'http_json', side_effect=urllib.error.URLError('offline')), contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(common._waitlist_ready())
        self.assertNotIn('launch_open', common._waitlist_state())

    def test_registered_area_is_retained_when_travelling(self):
        self.enrolled()
        common._save_waitlist_state(registered=True, region='us-ca')
        with mock.patch.object(common, 'http_json', return_value={**status(39), 'region':'us-ca', 'area':'California'}) as transport:
            common._waitlist_status()
        self.assertIn('?area=us-ca', transport.call_args.args[1])

    def test_wrong_or_inconsistent_server_counts_never_unlock(self):
        self.enrolled()
        for invalid in ({**status(39), 'open': True}, {**status(40), 'installations': '40'}, {**status(), 'installations': True}):
            with self.subTest(invalid=invalid), mock.patch.object(common, 'http_json', return_value=invalid):
                with self.assertRaises(common.WaitlistError):
                    common._waitlist_status()
        self.assertNotIn('launch_open', common._waitlist_state())

    def test_unenrolled_existing_users_never_call_waitlist_service(self):
        with mock.patch.object(common, 'http_json', side_effect=AssertionError('no new dependency')):
            self.assertTrue(common._waitlist_ready())

    def test_watch_transitions_from_39_to_40_and_json_is_parseable(self):
        self.enrolled()
        output = io.StringIO()
        with mock.patch.object(common, 'http_json', side_effect=[status(39), status(40)]), mock.patch.object(common.time, 'sleep'), contextlib.redirect_stdout(output):
            common.cmd_waitlist(['--watch', '--json'])
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([line['open'] for line in lines], [False, True])

    def test_registration_failure_is_not_reported_as_counted(self):
        with mock.patch.object(common, 'http_json', side_effect=urllib.error.HTTPError('', 403, 'Forbidden', {}, None)), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                common.cmd_waitlist(['join'])
        self.assertFalse(common._waitlist_state().get('registered', False))

    def test_corrupt_local_id_is_preserved_and_never_replaced_with_a_duplicate(self):
        identity = self.home / 'waitlist-installation-id'
        identity.write_text('invalid')
        with self.assertRaises(common.WaitlistError):
            common._register_waitlist()
        self.assertEqual(identity.read_text(), 'invalid')


if __name__ == '__main__':
    unittest.main()
