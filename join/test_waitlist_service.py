import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent))
import join

class WaitlistService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        (self.home/'waitlist-installation-id').write_text('a'*32)
        (self.home/'waitlist.json').write_text(json.dumps({'registered':True}))
    def response(self, count):
        return subprocess.CompletedProcess([], 0, json.dumps({'installations':count,'target':40,'open':count>=40}))
    def wait(self, run, sleep):
        with contextlib.redirect_stdout(io.StringIO()):
            join.wait_for_waitlist_launch(home=self.home, run=run, sleep=sleep)
    def test_waits_for_40_then_returns_to_start_serving(self):
        run=mock.Mock(side_effect=[self.response(1),self.response(39),self.response(40)])
        sleep=mock.Mock()
        self.wait(run,sleep)
        self.assertEqual(run.call_count,3)
        self.assertEqual(sleep.call_args_list,[mock.call(30),mock.call(30)])
    def test_connectivity_failure_retries_without_starting_early(self):
        run=mock.Mock(side_effect=[OSError('offline'),self.response(39),self.response(40)])
        sleep=mock.Mock()
        self.wait(run,sleep)
        self.assertEqual(sleep.call_args_list,[mock.call(60),mock.call(30)])
    def test_previously_opened_launch_needs_no_connection_after_reboot(self):
        (self.home/'waitlist.json').write_text(json.dumps({'launch_open':True}))
        run=mock.Mock(side_effect=AssertionError('must not call'))
        self.wait(run,mock.Mock())
        run.assert_not_called()
    def test_unenrolled_users_do_not_wait(self):
        (self.home/'waitlist-installation-id').unlink()
        run=mock.Mock()
        self.wait(run,mock.Mock())
        run.assert_not_called()
    def test_failed_registration_is_retried_with_same_native_cli(self):
        (self.home/'waitlist.json').unlink()
        run=mock.Mock(side_effect=[subprocess.CompletedProcess([],2,'{}'),self.response(40)])
        self.wait(run,mock.Mock())
        self.assertIn('join',run.call_args_list[0].args[0])
    def test_reset_reenrols_same_installation_without_manual_command(self):
        missing=subprocess.CompletedProcess([],0,json.dumps({'installations':0,'target':40,'open':False,'registered':False}))
        run=mock.Mock(side_effect=[missing,self.response(40)])
        self.wait(run,mock.Mock())
        self.assertNotIn('join',run.call_args_list[0].args[0])
        self.assertIn('join',run.call_args_list[1].args[0])

    def test_invalid_success_never_opens_gate(self):
        invalid=subprocess.CompletedProcess([],0,json.dumps({'installations':1,'target':40,'open':True}))
        run=mock.Mock(side_effect=[invalid,self.response(40)])
        sleep=mock.Mock()
        self.wait(run,sleep)
        sleep.assert_called_once_with(60)
    def test_stopping_service_interrupts_wait_cleanly(self):
        with self.assertRaises(KeyboardInterrupt):
            self.wait(mock.Mock(return_value=self.response(1)),mock.Mock(side_effect=KeyboardInterrupt))

if __name__=='__main__': unittest.main()
