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
            'printf "%s\\n" "$metrics" > "$EVAL_OUT/valid_eval_results.json"\n'
            'if [[ "$EVAL_OUT" == */merged-scenario ]]; then\n'
            '  touch "${PUBLISH_SHIM_READY:-${TMPDIR:-/tmp}/worldlab-test-publish-ready}"\n'
            'fi\n')

    def test_success_prints_completion_marker(self):
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EVAL_ALL_DONE", result.stdout)
        self.assertTrue((self.out / "base-visual").is_dir())
        for tag in ("base-visual", "merged-visual", "base-action",
                    "merged-action", "base-scenario", "merged-scenario"):
            self.assertEqual(len(list((self.out / tag).glob("*_eval_results.json"))), 1)

    def test_parent_path_glob_metacharacters_are_literal(self):
        self.out = self.root / "eval[1]" / "results"
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EVAL_ALL_DONE", result.stdout)
        self.assertTrue((self.out / "base-visual").is_dir())
        self.assertFalse((self.root / "eval1").exists())

    def test_quoted_tilde_paths_are_normalized(self):
        result = self.run_compare({"HOME": str(self.root),
                                   "WORK_DIR": "~/videos", "EVAL_OUT": "~/results"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EVAL_ALL_DONE", result.stdout)
        self.assertTrue((self.root / "results" / "base-visual").is_dir())
        self.assertFalse((self.root / "~").exists())

    def test_newline_path_inputs_are_rejected_before_evaluation(self):
        for variable in ("WORK_DIR", "EVAL_OUT"):
            with self.subTest(variable=variable):
                env = {variable: f"{self.root}/unsafe\n{self.out}"}
                result = self.run_compare(env)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("Refusing path containing a newline", result.stderr)
                self.assertFalse((self.root / "unsafe").exists())
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob(".worldlab-eval.*")))

    def test_newline_symlink_targets_are_rejected_before_evaluation(self):
        marker = self.root / "evaluated"
        self.write_eval(f'touch "{marker}"\n' + self.valid_results_body())
        target = self.root / "safe\nhome" / "user"
        target.mkdir(parents=True)
        link = self.root / "link"
        link.symlink_to(target, target_is_directory=True)
        for variable in ("WORK_DIR", "EVAL_OUT"):
            with self.subTest(variable=variable):
                if variable == "WORK_DIR":
                    shutil.copytree(self.work, target / "videos")
                    work, out = link / "videos", self.out
                else:
                    work, out = self.work, link / "results"
                result = self.run_compare({"WORK_DIR": str(work), "EVAL_OUT": str(out)})
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("Refusing normalized path containing a newline", result.stderr)
                self.assertIn(variable, result.stderr)
                self.assertFalse(marker.exists())
                self.assertFalse(self.out.exists())
                self.assertFalse((self.root / "home").exists())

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
              '  rm -f "$EVAL_OUT/valid_eval_results.json"\n'
              '  printf "%s\\n" \'{"temporal_consistency": [0.5, 1.0]}\' '
              '> "$EVAL_OUT/invalid_eval_results.json"\n'
              'fi\n')
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("expected metrics", result.stderr)

    def test_non_finite_metrics_are_rejected(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value):
                self.write_eval(
                    self.valid_results_body()
                    + 'if [[ "$EVAL_OUT" == */base-visual ]]; then\n'
                      '  rm -f "$EVAL_OUT/valid_eval_results.json"\n'
                      f'  printf "%s\\n" \'{{"temporal_consistency": [{value}, 1.0], '
                      '"aesthetic_quality": [0.5, 1.0], '
                      '"imaging_quality": [0.5, 1.0], '
                      '"motion_smoothness": [0.5, 1.0]}\' '
                      '> "$EVAL_OUT/invalid_eval_results.json"\n'
                      'fi\n')
                result = self.run_compare()
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("invalid metric temporal_consistency", result.stderr)

    def test_publish_failure_preserves_previous_results(self):
        previous = self.out / "previous.txt"
        previous.parent.mkdir()
        previous.write_text("keep", encoding="utf-8")
        shim = self.root / "shim"
        shim.mkdir()
        for command in ("mv", "python3"):
            path = shim / command
            path.write_text(
                "#!/bin/bash\n"
                'if [[ -e "${PUBLISH_SHIM_READY:-}" ]]; then exit 9; fi\n'
                "exit 0\n", encoding="utf-8")
            path.chmod(0o755)
        ready = self.root / "publish-ready"
        result = self.run_compare({"PATH": f"{shim}:{os.environ['PATH']}",
                                   "PUBLISH_SHIM_READY": str(ready)})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertEqual(previous.read_text(encoding="utf-8"), "keep")

    def test_publish_rolls_back_when_final_rename_fails(self):
        from unittest import mock

        previous = self.out / "previous.txt"
        previous.parent.mkdir()
        previous.write_text("keep", encoding="utf-8")
        staged = self.root / ".worldlab-eval.test"
        staged.mkdir()
        (staged / "new.txt").write_text("new", encoding="utf-8")
        script = (self.root / "tools" / "run-eval-compare.sh").read_text(encoding="utf-8")
        publish = script.rsplit("<<'PY'\n", 2)[2].split("\nPY\n", 1)[0]
        original = Path.replace

        def fail_staged(path, target):
            if path == staged:
                raise OSError("injected publish failure")
            return original(path, target)

        with mock.patch("sys.argv", ["publish", str(self.out), str(staged)]), \
                mock.patch.object(Path, "replace", fail_staged):
            with self.assertRaisesRegex(OSError, "injected publish failure"):
                exec(compile(publish, "<publish>", "exec"), {"__name__": "__main__"})
        self.assertEqual(previous.read_text(encoding="utf-8"), "keep")
        self.assertFalse(self.out.with_name(self.out.name + ".previous").exists())

    def test_first_publication_failure_preserves_original_error(self):
        from unittest import mock

        staged = self.root / ".worldlab-eval.test"
        staged.mkdir()
        (staged / "new.txt").write_text("new", encoding="utf-8")
        script = (self.root / "tools" / "run-eval-compare.sh").read_text(encoding="utf-8")
        publish = script.rsplit("<<'PY'\n", 2)[2].split("\nPY\n", 1)[0]
        original = Path.replace

        def fail_staged(path, target):
            if path == staged:
                raise OSError("injected first publication failure")
            return original(path, target)

        with mock.patch("sys.argv", ["publish", str(self.out), str(staged)]), \
                mock.patch.object(Path, "replace", fail_staged):
            with self.assertRaisesRegex(OSError, "injected first publication failure"):
                exec(compile(publish, "<publish>", "exec"), {"__name__": "__main__"})
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_name(self.out.name + ".previous").exists())
        self.assertEqual((staged / "new.txt").read_text(encoding="utf-8"), "new")

    def test_unsafe_output_paths_are_rejected(self):
        sandbox = self.root / "sandbox"
        shutil.copytree(self.root / "tools", sandbox / "tools")
        sentinel = sandbox / "sentinel"
        sentinel.write_text("keep", encoding="utf-8")
        for out in (str(sandbox), str(sentinel), str(sandbox / ".." / sandbox.name)):
            with self.subTest(out=out):
                env = dict(os.environ, WORK_DIR=str(sandbox / "videos"), EVAL_OUT=out)
                result = subprocess.run(
                    ["bash", str(sandbox / "tools" / "run-eval-compare.sh")],
                    env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("Refusing unsafe EVAL_OUT", result.stderr)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_output_ancestor_of_work_directory_is_rejected(self):
        project = self.root / "project"
        work = project / "videos"
        for arm in ("base", "merged"):
            (work / f"bench-{arm}").mkdir(parents=True)
            (work / f"bench-{arm}-mirror").mkdir()
        sentinel = project / "sentinel"
        sentinel.write_text("keep", encoding="utf-8")
        result = self.run_compare({"WORK_DIR": str(work), "EVAL_OUT": str(project)})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Refusing unsafe EVAL_OUT", result.stderr)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertTrue((work / "bench-base").is_dir())

    def test_reserved_input_output_paths_are_rejected(self):
        cases = (
            ("bench-base", False),
            ("bench-merged", False),
            ("bench-base-mirror", True),
            ("bench-merged-mirror", True),
            ("bench-base-scen", True),
            ("bench-merged-scen", True),
            ("bench-custom-mirror", True),
            ("bench-custom-scen", True),
        )
        for name, nested in cases:
            with self.subTest(name=name):
                reserved = self.work / name
                reserved.mkdir(parents=True, exist_ok=True)
                sentinel = reserved / "sentinel"
                sentinel.write_text("keep", encoding="utf-8")
                out = reserved / "results" if nested else reserved
                result = self.run_compare({"EVAL_OUT": str(out)})
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("Refusing unsafe EVAL_OUT", result.stderr)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_symlinked_output_is_rejected_without_touching_target(self):
        target = self.root / "target"
        target.mkdir()
        sentinel = target / "sentinel"
        sentinel.write_text("keep", encoding="utf-8")
        self.out.symlink_to(target, target_is_directory=True)
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Refusing unsafe EVAL_OUT", result.stderr)
        self.assertTrue(self.out.is_symlink())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertFalse(list(target.glob("*-visual")))

    def test_symlinked_work_directory_reports_offending_path(self):
        target = self.root / "work-target"
        self.work.rename(target)
        self.work.symlink_to(target, target_is_directory=True)
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("EVAL_ALL_DONE", result.stdout)
        self.assertIn("Refusing unsafe WORK_DIR (symlink)", result.stderr)
        self.assertIn(str(self.work), result.stderr)
        self.assertNotIn(str(self.out), result.stderr)
        self.assertTrue(self.work.is_symlink())
        self.assertFalse(self.out.exists())

    def test_symlinked_reserved_input_cannot_alias_output(self):
        for name in ("bench-base", "bench-custom-mirror"):
            with self.subTest(name=name):
                target = self.root / f"target-{name}"
                target.mkdir()
                sentinel = target / "sentinel"
                sentinel.write_text("keep", encoding="utf-8")
                reserved = self.work / name
                if reserved.exists():
                    shutil.rmtree(reserved)
                reserved.symlink_to(target, target_is_directory=True)
                result = self.run_compare({"EVAL_OUT": str(target)})
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("EVAL_ALL_DONE", result.stdout)
                self.assertIn("Refusing unsafe EVAL_OUT", result.stderr)
                self.assertTrue(reserved.is_symlink())
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
                self.assertFalse(list(target.glob("*-visual")))
                reserved.unlink()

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
        shutil.copy2(ROOT / "tools" / "run_interactive.py", self.root / "tools")
        self.log = self.root / "arms.log"
        self.images = self.root / "images"
        (self.images / "beach").mkdir(parents=True)
        (self.images / "forest").mkdir()
        for name in ("00.png", "01.png", "02.png", "03.png", "00.jpg"):
            (self.images / "beach" / name).write_bytes(b"image")
        for name in ("01.png", "02.png", "03.png", "00.jpg"):
            (self.images / "forest" / name).write_bytes(b"image")
        for command, body in {
                "bench_actions.py": (
                    "SUPPORTED_ACTIONS = ('forward', 'left', 'right')\n"
                    "def action_cond(action): return ([0], [0.0])\n"),
                "preview_terminal.py": "",
                "bench_plan.py": (
                    "import argparse, json, os, sys\n"
                    "sys.path.insert(0, os.path.dirname(__file__))\n"
                    "from run_interactive import _bench_items\n"
                    "images, scenes, standard, mirror = sys.argv[1:]\n"
                    "for mirrors, plan_file in ((0, standard), (8, mirror)):\n"
                    "    args = argparse.Namespace(bench_images=images, bench_scenes=scenes, "
                    "bench_actions=None, bench_mirror=mirrors, frames=12)\n"
                    "    names = [f'{index:04d}_{name}.mp4' for index, name, _, _ in _bench_items(args)]\n"
                    "    if os.environ.get('EXPECTED_NAMES'):\n"
                    "        names = os.environ['EXPECTED_NAMES'].split(',')\n"
                    "    with open(plan_file, 'w') as f: json.dump(names, f)\n"),
        }.items():
            (self.root / "tools" / command).write_text(body, encoding="utf-8")
        python = self.root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(
            '#!/bin/bash\n'
            'if [[ "$1" == "-" && "$2" == "beach,forest" && "$3" == *expected-standard.json ]]; then\n'
            '  exec python3 "$ROOT/tools/bench_plan.py" "${5:-$BENCH_IMAGES}" "$2" "$3" "$4"\n'
            'fi\n'
            'if [[ "$1" == "-" ]]; then exec python3 "$@"; fi\n'
            'printf "%s\\n" "$*" >> "$ARM_LOG"\n'
            'exec python3 "$ROOT/bench.py" "$@"\n', encoding="utf-8")
        python.chmod(0o755)

    def write_bench(self, body):
        (self.root / "bench.py").write_text(body, encoding="utf-8")

    def run_compare(self, extra_env=None):
        env = dict(os.environ, ARM_LOG=str(self.log), ROOT=str(self.root),
                   BENCH_IMAGES=str(self.images))
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", str(self.root / "tools" / "run-bench-compare.sh")],
            env=env, capture_output=True, text=True)

    def successful_bench(self):
        self.write_bench(
            "import os, pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--bench-out') + 1])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "names = os.environ.get('EXPECTED_NAMES', '').split(',')\n"
            "for i, name in enumerate(names):\n"
            "    if os.environ.get('PARTIAL') and i >= len(names) // 2:\n"
            "        break\n"
            "    (out / name).write_bytes(b'video')\n")

    def test_failed_arm_stops_without_completion_marker(self):
        self.write_bench("raise SystemExit(7)\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_missing_expected_outputs_are_rejected(self):
        self.write_bench(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--bench-out') + 1])\n"
            "out.mkdir(parents=True)\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertIn("bench-base", result.stderr)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_empty_requested_scene_is_rejected_before_any_arm(self):
        for path in (self.images / "forest").iterdir():
            path.unlink()
        self.successful_bench()
        result = self.run_compare({"EXPECTED_NAMES": "0000_video.mp4,0001_video.mp4"})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertIn("no init PNGs for requested scene: forest", result.stderr)
        self.assertFalse(self.log.exists())

    def test_fake_png_entries_are_rejected_before_any_arm(self):
        for kind in ("directory", "broken-symlink"):
            with self.subTest(kind=kind):
                for path in (self.images / "forest").iterdir():
                    if path.is_dir() and not path.is_symlink():
                        path.rmdir()
                    else:
                        path.unlink()
                fake = self.images / "forest" / "fake.png"
                if kind == "directory":
                    fake.mkdir()
                else:
                    fake.symlink_to(self.images / "forest" / "missing.png")
                self.successful_bench()
                result = self.run_compare({"EXPECTED_NAMES": "0000_video.mp4"})
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("ALL_DONE", result.stdout)
                self.assertIn("no init PNGs for requested scene: forest", result.stderr)
                self.assertFalse(self.log.exists())
                if kind == "broken-symlink":
                    fake.unlink()
                else:
                    fake.rmdir()

    def test_complete_outputs_print_completion_marker(self):
        self.successful_bench()
        result = self.run_compare({"EXPECTED_NAMES": "0000_video.mp4,0001_video.mp4"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ALL_DONE", result.stdout)
        for arm in ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror"):
            self.assertEqual(
                sorted(p.name for p in (self.root / "outputs" / arm).glob("*.mp4")),
                ["0000_video.mp4", "0001_video.mp4"])

    def test_success_leaves_no_staging_directory(self):
        self.successful_bench()
        result = self.run_compare({"EXPECTED_NAMES": "0000_video.mp4,0001_video.mp4"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ALL_DONE", result.stdout)
        self.assertEqual(list((self.root / "outputs").glob(".bench-stage-*")), [])

    def test_custom_bench_images_used_for_planning_and_generation(self):
        custom = self.root / "custom-images"
        shutil.copytree(self.images, custom)
        shutil.rmtree(self.images)
        self.successful_bench()
        result = self.run_compare({"BENCH_IMAGES": str(custom),
                                   "EXPECTED_NAMES": "0000_video.mp4,0001_video.mp4"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ALL_DONE", result.stdout)
        arms = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(arms), 4)
        for arm in arms:
            self.assertIn(f"--bench-images {custom}", arm)

    def test_stale_outputs_do_not_mask_shortened_run(self):
        for arm in ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror"):
            out = self.root / "outputs" / arm
            out.mkdir(parents=True)
            (out / "0000_video.mp4").write_bytes(b"stale")
            (out / "0001_video.mp4").write_bytes(b"stale")
        self.successful_bench()
        result = self.run_compare({"EXPECTED_NAMES": "0000_video.mp4,0001_video.mp4",
                                   "PARTIAL": "1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertEqual((self.root / "outputs" / "bench-base" / "0000_video.mp4").read_bytes(),
                         b"stale")
        self.assertEqual((self.root / "outputs" / "bench-base" / "0001_video.mp4").read_bytes(),
                         b"stale")

    def test_wrong_filenames_are_rejected(self):
        self.write_bench(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--bench-out') + 1])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / '0000_wrong.mp4').write_bytes(b'video')\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL_DONE", result.stdout)
        self.assertIn("bench-base", result.stderr)

    def test_benchmark_publish_rolls_back_on_failure(self):
        from unittest import mock

        names = ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror")
        staged = self.root / "staged"
        for name in names:
            (self.root / "outputs" / name).mkdir(parents=True)
            (self.root / "outputs" / name / "old.txt").write_text("old", encoding="utf-8")
            (staged / name).mkdir(parents=True)
            (staged / name / "new.txt").write_text("new", encoding="utf-8")
        script = (self.root / "tools" / "run-bench-compare.sh").read_text(encoding="utf-8")
        publish = script.rsplit("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        original = Path.replace
        calls = 0

        def fail_second(path, target):
            nonlocal calls
            if path.parent == staged:
                calls += 1
                if calls == 2:
                    raise OSError("injected benchmark publish failure")
            return original(path, target)

        with mock.patch("sys.argv", ["publish", str(self.root / "outputs"), str(staged)]), \
                mock.patch.object(Path, "replace", fail_second):
            with self.assertRaisesRegex(OSError, "injected benchmark publish failure"):
                exec(compile(publish, "<publish>", "exec"), {"__name__": "__main__"})
        for name in names:
            self.assertEqual((self.root / "outputs" / name / "old.txt").read_text(), "old")
            self.assertFalse((self.root / "outputs" / (name + ".previous")).exists())

    def test_benchmark_backup_failure_restores_completed_moves(self):
        from unittest import mock

        names = ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror")
        published = self.root / "outputs"
        staged = self.root / "staged"
        for name in names:
            (published / name).mkdir(parents=True)
            (published / name / "old.txt").write_text("old", encoding="utf-8")
            (staged / name).mkdir(parents=True)
            (staged / name / "new.txt").write_text("new", encoding="utf-8")
        script = (self.root / "tools" / "run-bench-compare.sh").read_text(encoding="utf-8")
        publish = script.rsplit("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        original = Path.replace
        calls = 0

        def fail_second_backup(path, target):
            nonlocal calls
            if path.parent == published and path.name in names:
                calls += 1
                if calls == 2:
                    raise OSError("injected benchmark backup failure")
            return original(path, target)

        with mock.patch("sys.argv", ["publish", str(published), str(staged)]), \
                mock.patch.object(Path, "replace", fail_second_backup):
            with self.assertRaisesRegex(OSError, "injected benchmark backup failure"):
                exec(compile(publish, "<publish>", "exec"), {"__name__": "__main__"})
        for name in names:
            self.assertEqual((published / name / "old.txt").read_text(), "old")
            self.assertFalse((published / (name + ".previous")).exists())

    def test_benchmark_publish_removes_new_arms_on_failure(self):
        from unittest import mock

        names = ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror")
        previous = {"bench-base", "bench-base-mirror"}
        published = self.root / "outputs"
        staged = self.root / "staged"
        for name in names:
            if name in previous:
                (published / name).mkdir(parents=True)
                (published / name / "old.txt").write_text("old", encoding="utf-8")
            (staged / name).mkdir(parents=True)
            (staged / name / "new.txt").write_text("new", encoding="utf-8")
        script = (self.root / "tools" / "run-bench-compare.sh").read_text(encoding="utf-8")
        publish = script.rsplit("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        original = Path.replace
        calls = 0

        def fail_third_publish(path, target):
            nonlocal calls
            if path.parent == staged:
                calls += 1
                if calls == 3:
                    raise OSError("injected benchmark publish failure")
            return original(path, target)

        with mock.patch("sys.argv", ["publish", str(published), str(staged)]), \
                mock.patch.object(Path, "replace", fail_third_publish):
            with self.assertRaisesRegex(OSError, "injected benchmark publish failure"):
                exec(compile(publish, "<publish>", "exec"), {"__name__": "__main__"})
        for name in names:
            target = published / name
            if name in previous:
                self.assertEqual((target / "old.txt").read_text(), "old")
            else:
                self.assertFalse(target.exists())
            self.assertFalse((published / (name + ".previous")).exists())


class TestBenchPlan(unittest.TestCase):
    def test_valid_png_symlinks_remain_accepted(self):
        import argparse
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_interactive", ROOT / "tools" / "run_interactive.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp)
            (images / "beach").mkdir()
            target = images / "target.png"
            target.write_bytes(b"image")
            (images / "beach" / "00.png").symlink_to(target)
            args = argparse.Namespace(
                bench_images=str(images), bench_scenes="beach", bench_actions="forward",
                bench_mirror=0, frames=12)
            items = module._bench_items(args)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0][3], str(images / "beach" / "00.png"))

    def test_real_image_extensions_determine_expected_counts(self):
        import argparse
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_interactive", ROOT / "tools" / "run_interactive.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import bench_actions
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp)
            (images / "beach").mkdir()
            (images / "forest").mkdir()
            for name in ("00.png", "01.png", "02.png", "03.png"):
                (images / "beach" / name).write_bytes(b"image")
            for name in ("01.png", "02.png", "03.png"):
                (images / "forest" / name).write_bytes(b"image")
            (images / "forest" / "00.jpg").write_bytes(b"image")
            args = argparse.Namespace(
                bench_images=str(images), bench_scenes="beach,forest",
                bench_actions=None, bench_mirror=0, frames=12)
            self.assertEqual(len(module._bench_items(args)), 91)
            args.bench_mirror = 8
            self.assertEqual(len(module._bench_items(args)), 147)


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
                mock.patch.object(module.os.path, "lexists", return_value=False), \
                mock.patch.object(module.os.path, "isfile", return_value=False), \
                mock.patch.object(module.os, "makedirs"), \
                redirect_stdout(output):
            with self.assertRaises(SystemExit) as raised:
                module.run_bench(args, Pipeline(), "universal", {}, [None])
        self.assertNotEqual(raised.exception.code, 0)
        self.assertIn("MISSING", output.getvalue())
        self.assertNotIn("[bench done]", output.getvalue())

    def test_stale_video_is_removed_and_not_published(self):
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

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = root / "outputs"
            outputs.mkdir()
            stale = outputs / "init.png.mp4"
            stale.write_bytes(b"stale")
            out_dir = root / "bench"
            args = argparse.Namespace(
                bench_images="unused", bench_scenes="beach", bench_actions="forward",
                frames=12, bench_mirror=0, bench_limit=0, bench_out=str(out_dir), seed=0)
            items = [(0, "forward", None, "/tmp/init.png")]
            output = io.StringIO()
            streaming = types.SimpleNamespace(set_seed=lambda seed: None)
            with mock.patch.dict(sys.modules, {"inference_streaming": streaming}), \
                    mock.patch.object(module, "ROOT", str(root)), \
                    mock.patch.object(module, "_bench_items", return_value=items), \
                    redirect_stdout(output):
                with self.assertRaises(SystemExit) as raised:
                    module.run_bench(args, Pipeline(), "universal", {}, [None])
            self.assertNotEqual(raised.exception.code, 0)
            self.assertIn("MISSING", output.getvalue())
            self.assertFalse(stale.exists())
            self.assertFalse((out_dir / "0000_forward.mp4").exists())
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
