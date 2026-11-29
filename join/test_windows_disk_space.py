import contextlib
import errno
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parent))
import join

class WindowsDiskSpace(unittest.TestCase):
    def test_full_temp_drive_reports_actionable_error_before_touching_existing_task(self):
        with tempfile.TemporaryDirectory() as home:
            stderr=io.StringIO()
            with mock.patch.object(Path,'home',return_value=Path(home)), mock.patch.object(Path,'write_bytes',side_effect=OSError(errno.ENOSPC,'full')), mock.patch.object(join.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout='user',stderr='')) as run, contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as caught:
                    join.install_windows_service(['python','join.py'])
            self.assertEqual(caught.exception.code,1)
            self.assertIn('disk is full',stderr.getvalue())
            self.assertIn('TEMP/TMP',stderr.getvalue())
            self.assertIn('common join again',stderr.getvalue())
            self.assertFalse(any(call.args[0][0]=='schtasks' for call in run.call_args_list))
    def test_full_temp_folder_falls_back_to_common_folder(self):
        original=Path.write_bytes
        attempted=[]
        def write(path,data):
            attempted.append(path)
            if len(attempted)==1:raise OSError(errno.ENOSPC,'TEMP full')
            return original(path,data)
        with tempfile.TemporaryDirectory() as profile, mock.patch.object(Path,'write_bytes',write):
            temporary,path=join._prepare_windows_task_file(b'<Task/>',Path(profile))
            try:
                self.assertEqual(path.read_bytes(),b'<Task/>')
                self.assertEqual(path.parent.parent,Path(profile))
            finally:temporary.cleanup()
        self.assertEqual(len(attempted),2)

    def test_full_profile_drive_is_also_handled(self):
        with mock.patch.object(join,'_install_windows_service',side_effect=OSError(errno.ENOSPC,'full')), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):join.install_windows_service(['python','join.py'])
    def test_windows_disk_full_code_is_handled(self):
        error=OSError('disk full');error.winerror=112
        with mock.patch.object(join,'_install_windows_service',side_effect=error), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):join.install_windows_service(['python','join.py'])
    def test_other_os_errors_are_not_misreported_as_disk_full(self):
        with mock.patch.object(join,'_install_windows_service',side_effect=PermissionError(errno.EACCES,'denied')):
            with self.assertRaises(PermissionError):join.install_windows_service(['python','join.py'])

if __name__=='__main__':unittest.main()
