"""Execute the actual Windows batch file from a different, space-containing path."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.name == 'nt', 'Windows launcher')
class LauncherTests(unittest.TestCase):
    def run_launcher(self, fail=False):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='Apertus launcher ') as temporary:
            directory = Path(temporary) / '带空格的启动目录 with spaces'
            directory.mkdir()
            launcher = directory / '启动 Apertus Mundus.cmd'
            launcher.write_bytes((root / launcher.name).read_bytes())
            (directory / 'main.py').write_text(
                'from pathlib import Path\n'
                'Path("startup.ok").write_text(str(Path.cwd()), encoding="utf-8")\n'
                f'raise SystemExit({1 if fail else 0})\n', encoding='utf-8')
            result = subprocess.run(['cmd.exe', '/d', '/c', str(launcher)], cwd=temporary,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=20)
            marker = directory / 'startup.ok'
            self.assertTrue(marker.exists(), repr(result.stdout))
            self.assertEqual(marker.read_text(encoding='utf-8'), str(directory))
            return result

    def test_opens_project_with_spaces_and_chinese_path(self):
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, repr(result.stdout))

    def test_failure_is_readable_and_returns_failure(self):
        result = self.run_launcher(fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'could not start', result.stdout)

    def test_batch_uses_ascii_and_windows_line_endings(self):
        data = (Path(__file__).resolve().parents[1] / '启动 Apertus Mundus.cmd').read_bytes()
        data.decode('ascii')
        self.assertNotIn(b'\n', data.replace(b'\r\n', b''))
