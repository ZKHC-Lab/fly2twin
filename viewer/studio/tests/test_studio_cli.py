"""The dedicated browser profile: made on launch, removed on close, leftovers swept on the next launch."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio_cli  # noqa: E402

BROWSER = """#!/bin/sh
for a in "$@"; do case "$a" in --user-data-dir=*) d="${a#*=}";; esac; done
mkdir -p "$d/Default/Cache"
echo data > "$d/Default/Cache/data"
exec sleep 60
"""


def ended_pid():
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


@unittest.skipIf(os.name == "nt", "uses a shell script as the browser")
class BrowserProfile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": folder.name})
        env.start()
        self.addCleanup(env.stop)
        self.profiles = studio_cli.cache_root() / "profiles"
        self.profiles.mkdir()
        self.browser = self.root / "browser"
        self.browser.write_text(BROWSER)
        self.browser.chmod(0o700)

    def leftover(self, pid, lock=None):
        profile = self.profiles / f"{pid}-{time.time_ns()}"
        (profile / "Default").mkdir(parents=True)
        (self.profiles / f"{profile.name}.log").write_text("log")
        if lock:
            (profile / "SingletonLock").symlink_to(f"host-name-{lock}")
        return profile

    def test_closing_removes_the_profile_and_the_next_launch_the_log(self):
        process, profile, log = studio_cli.launch_browser(str(self.browser), "http://127.0.0.1/")
        self.addCleanup(process.kill)
        deadline = time.time() + 10
        while not (profile / "Default/Cache/data").exists() and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue((profile / "Default/Cache/data").exists())
        studio_cli.close_browser(process, profile)
        self.assertIsNotNone(process.poll())
        self.assertFalse(profile.exists())
        self.assertTrue(log.exists())

    def test_launching_sweeps_what_a_killed_workbench_left(self):
        stale = self.leftover(ended_pid(), lock=ended_pid())
        process, profile, _ = studio_cli.launch_browser(str(self.browser), "http://127.0.0.1/")
        studio_cli.close_browser(process, profile)
        self.assertFalse(stale.exists())
        self.assertFalse((self.profiles / f"{stale.name}.log").exists())

    def test_profiles_in_use_stay(self):
        workbench = self.leftover(os.getpid())
        browser = self.leftover(ended_pid(), lock=os.getpid())   # the workbench was killed, its browser lives on
        other = self.profiles / "not-ours"
        other.mkdir()
        studio_cli.sweep_profiles(self.profiles)
        for profile in (workbench, browser):
            self.assertTrue(profile.exists())
            self.assertTrue((self.profiles / f"{profile.name}.log").exists())
        self.assertTrue(other.exists())
        done = subprocess.Popen(["true"])
        done.wait()
        studio_cli.close_browser(done, browser)
        self.assertTrue(browser.exists())

    def test_a_browser_that_does_not_start_leaves_no_profile(self):
        with self.assertRaises(OSError):
            studio_cli.launch_browser(str(self.root / "missing"), "http://127.0.0.1/")
        self.assertEqual([p for p in self.profiles.iterdir() if p.is_dir()], [])


if __name__ == "__main__":
    unittest.main()
