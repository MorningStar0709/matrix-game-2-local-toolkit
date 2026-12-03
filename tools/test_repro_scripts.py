"""Focused regression tests for the public reproduction shell entrypoints."""
import json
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
        self.write_eval(self.valid_results_body())

    def write_eval(self, body):
        path = self.root / "tools" / "run_eval.sh"
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")

    def run_compare(self, extra_env=None):
        env = dict(os.environ, WORK_DIR=str(self.work), EVAL_OUT=str(self.out))
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", str(self.root / "tools" / "run-eval-compare.sh")],
            env=env, capture_output=True, text=True)

    def valid_results_body(self):
        return (
            'mkdir -p "$EVAL_OUT"\n'
            'case "$2" in\n'
            '  *action_control*) metrics=\'{"action_control": [[0.5, 0.6], 1.0]}\' ;;\n'
            '  *scenario_consistency*) metrics=\'{"scenario_consistency": [0.9, 1.0]}\' ;;\n'
            '  *) metrics=\'{"temporal_consistency": [0.5, 1.0], '
            '"aesthetic_quality": [0.6, 1.0], '
            '"imaging_quality": [0.7, 1.0], '
            '"motion_smoothness": [0.8, 1.0]}\' ;;\n'
            'esac\n'
            'printf "%s\\n" "$metrics" > "$EVAL_OUT/valid_eval_results.json"\n')

    def test_success_prints_completion_marker(self):
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EVAL_ALL_DONE", result.stdout)
        self.assertTrue((self.out / "base-visual").is_dir())
        for tag in ("base-visual", "merged-visual", "base-action",
                    "merged-action", "base-scenario", "merged-scenario"):
            self.assertEqual(len(list((self.out / tag).glob("*_eval_results.json"))), 1)

    def test_zero_result_run_is_rejected(self):
        self.write_eval('mkdir -p "$EVAL_OUT"\nexit 0\n')
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("No fresh valid result for base-visual", result.stderr)

    def test_stale_result_run_is_rejected(self):
        self.write_eval('mkdir -p "$EVAL_OUT"\nexit 0\n')
        for tag in ("base-visual", "merged-visual", "base-action",
                    "merged-action", "base-scenario", "merged-scenario"):
            arm = self.out / tag
            arm.mkdir(parents=True)
            stale = arm / "stale_eval_results.json"
            metric = ("action_control" if tag.endswith("action") else
                      "scenario_consistency" if tag.endswith("scenario") else
                      "temporal_consistency")
            stale.write_text(json.dumps({metric: [0.1, 1.0]}), encoding="utf-8")
            os.utime(stale, (1, 1))
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("No fresh valid result for base-visual", result.stderr)

    def test_result_with_missing_metric_is_rejected(self):
        self.write_eval(
            self.valid_results_body()
            + 'if [[ "$EVAL_OUT" == */base-visual ]]; then\n'
              '  printf "%s\\n" \'{"temporal_consistency": [0.5, 1.0]}\' '
              '> "$EVAL_OUT/invalid_eval_results.json"\n'
              'fi\n')
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("base-visual", result.stderr)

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


class TestBenchCompareFailFast(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "tools").mkdir()
        shutil.copy2(ROOT / "tools" / "run-bench-compare.sh", self.root / "tools")
        self.log = self.root / "arms.log"

    def write_bench(self, body):
        path = self.root / "bench.py"
        path.write_text(body, encoding="utf-8")
        python = self.root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(
            '#!/bin/bash\nprintf "%s\\n" "$*" >> "$ARM_LOG"\n'
            'exec python3 "$ROOT/bench.py" "$@"\n', encoding="utf-8")
        python.chmod(0o755)

    def run_compare(self):
        env = dict(os.environ, ARM_LOG=str(self.log), ROOT=str(self.root))
        return subprocess.run(
            ["bash", str(self.root / "tools" / "run-bench-compare.sh")],
            env=env, capture_output=True, text=True)

    def test_failed_arm_stops_without_completion_marker(self):
        self.write_bench("raise SystemExit(7)\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_missing_expected_outputs_are_rejected(self):
        self.write_bench("raise SystemExit(0)\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertIn("bench-base", result.stderr)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_complete_outputs_print_completion_marker(self):
        self.write_bench(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--bench-out') + 1])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "for i in range(104 if '--bench-mirror' not in sys.argv else 168):\n"
            "    (out / f'{i:04d}_video.mp4').write_bytes(b'video')\n")
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ALL_DONE", result.stdout)
        self.assertIn("bench-base 104", result.stdout)
        self.assertIn("bench-base-mirror 168", result.stdout)


class TestBenchRunMissingOutput(unittest.TestCase):
    def test_missing_video_is_an_error(self):
        import argparse
        import importlib.util
        import io
        import sys
        import types
        from contextlib import redirect_stdout
        from unittest import mock

        spec = importlib.util.spec_from_file_location(
            "run_interactive", ROOT / "tools" / "run_interactive.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class Pipeline:
            def generate_videos(self, mode):
                pass

        args = argparse.Namespace(
            bench_images="unused", bench_scenes="beach", bench_actions="forward",
            frames=12, bench_mirror=0, bench_limit=0, bench_out="unused", seed=0)
        items = [(0, "forward", None, "/tmp/init.png")]
        output = io.StringIO()
        streaming = types.SimpleNamespace(set_seed=lambda seed: None)
        with mock.patch.dict(sys.modules, {"inference_streaming": streaming}), \
                mock.patch.object(module, "_bench_items", return_value=items), \
                mock.patch.object(module.os.path, "exists", return_value=False), \
                mock.patch.object(module.os, "makedirs"), \
                redirect_stdout(output):
            with self.assertRaises(SystemExit) as raised:
                module.run_bench(args, Pipeline(), "universal", {}, [None])
        self.assertNotEqual(raised.exception.code, 0)
        self.assertIn("MISSING", output.getvalue())
        self.assertNotIn("[bench done]", output.getvalue())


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
