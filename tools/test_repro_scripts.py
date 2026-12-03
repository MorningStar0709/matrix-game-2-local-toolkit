"""Focused regression tests for the public reproduction shell entrypoints."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestEvalCompareFailFast(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "tools").mkdir()
        shutil.copy2(ROOT / "tools" / "run-eval-compare.sh", self.root / "tools")
        self.work = self.root / "videos"
        self.out = self.root / "results"
        for arm in ("base", "merged"):
            (self.work / f"bench-{arm}").mkdir(parents=True)
            (self.work / f"bench-{arm}-mirror").mkdir()
        self.write_eval('mkdir -p "$EVAL_OUT"\nexit 0\n')

    def write_eval(self, body):
        path = self.root / "tools" / "run_eval.sh"
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")

    def run_compare(self, extra_env=None):
        env = dict(os.environ, WORK_DIR=str(self.work), EVAL_OUT=str(self.out))
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", str(self.root / "tools" / "run-eval-compare.sh")],
            env=env, capture_output=True, text=True)

    def test_success_prints_completion_marker(self):
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EVAL_ALL_DONE", result.stdout)
        self.assertTrue((self.out / "base-visual").is_dir())

    def test_failed_arm_stops_without_completion_marker(self):
        self.write_eval("exit 7\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Evaluation arm base-visual failed", result.stderr)

    def test_missing_mirror_directory_stops_without_completion_marker(self):
        (self.work / "bench-base-mirror").rename(self.work / "saved-mirror")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Missing mirror directory", result.stderr)

    def test_summary_failure_does_not_print_completion_marker(self):
        self.write_eval(
            'mkdir -p "$EVAL_OUT"\n'
            "printf '{invalid json' > \"$EVAL_OUT/bad_eval_results.json\"\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)

    def test_mirror_copy_failure_stops_without_completion_marker(self):
        shim = self.root / "shim"
        shim.mkdir()
        cp = shim / "cp"
        cp.write_text("#!/bin/bash\nexit 9\n", encoding="utf-8")
        cp.chmod(0o755)
        (self.work / "bench-base-mirror" / "0000_Mirror_test.mp4").write_bytes(b"video")
        result = self.run_compare({"PATH": f"{shim}:{os.environ['PATH']}"})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Failed to filter mirror video", result.stderr)


class TestSetupCleanup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shim = self.root / "shim"
        shim.mkdir()
        git = shim / "git"
        git.write_text(
            "#!/bin/bash\n"
            'if [[ "$1" == clone ]]; then\n'
            '  mkdir -p "${@: -1}"\n'
            '  printf prepared > "${@: -1}/prepared"\n'
            '  if [[ "${CONCURRENT_TARGET:-}" && "${CLONE_RC:-0}" != 0 ]]; then\n'
            '    mkdir -p "$CONCURRENT_TARGET"\n'
            '    printf precious > "$CONCURRENT_TARGET/keep"\n'
            '  fi\n'
            '  exit "${CLONE_RC:-0}"\n'
            'fi\n'
            'if [[ "$3" == checkout ]]; then exit "${CHECKOUT_RC:-0}"; fi\n'
            'if [[ "$3" == apply ]]; then exit "${APPLY_RC:-0}"; fi\n'
            "exit 0\n", encoding="utf-8")
        git.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}")

    def run_setup(self, destination, output_stream=None, **extra):
        env = dict(self.env, WORLDLAB_UPSTREAM_DIR=str(destination), **extra)
        kwargs = {"stdout": output_stream, "stderr": subprocess.PIPE} if output_stream is not None else {
            "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "setup_upstream.sh")],
            env=env, text=True, **kwargs)

    def assert_no_temporary_clone(self):
        self.assertEqual(list(self.root.glob("upstream.tmp.*")), [])

    def test_clone_failure_leaves_no_temporary_or_target_directory(self):
        destination = self.root / "upstream"
        result = self.run_setup(destination, CLONE_RC="4")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(destination.exists())
        self.assert_no_temporary_clone()

    def test_checkout_failure_removes_temporary_clone(self):
        destination = self.root / "upstream"
        result = self.run_setup(destination, CHECKOUT_RC="5")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(destination.exists())
        self.assert_no_temporary_clone()

    def test_patch_failure_removes_temporary_clone(self):
        destination = self.root / "upstream"
        result = self.run_setup(destination, APPLY_RC="6")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(destination.exists())
        self.assert_no_temporary_clone()

    def test_success_produces_prepared_target(self):
        destination = self.root / "upstream"
        result = self.run_setup(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((destination / "prepared").read_text(encoding="utf-8"), "prepared")
        self.assert_no_temporary_clone()

    def test_trailing_slash_uses_sibling_temporary_clone(self):
        destination = self.root / "upstream"
        result = self.run_setup(f"{destination}/")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((destination / "prepared").read_text(encoding="utf-8"), "prepared")
        self.assertEqual(list(destination.glob(".tmp.*")), [])
        self.assert_no_temporary_clone()

    def test_concurrently_appearing_target_is_not_deleted(self):
        destination = self.root / "upstream"
        result = self.run_setup(destination, CLONE_RC="7", CONCURRENT_TARGET=str(destination))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((destination / "keep").read_text(encoding="utf-8"), "precious")
        self.assert_no_temporary_clone()

    def test_preexisting_directory_is_preserved(self):
        destination = self.root / "upstream"
        destination.mkdir()
        sentinel = destination / "keep"
        sentinel.write_text("precious", encoding="utf-8")
        result = self.run_setup(destination, CLONE_RC="7")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "precious")

    def test_output_failure_after_rename_preserves_completed_target(self):
        destination = self.root / "upstream"
        with open("/dev/full", "w") as full:
            result = self.run_setup(destination, output_stream=full)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((destination / "prepared").read_text(encoding="utf-8"), "prepared")
        self.assert_no_temporary_clone()


if __name__ == "__main__":
    unittest.main(verbosity=2)
