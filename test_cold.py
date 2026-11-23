"""Run: python3 test_cold.py

Each test builds a fake home and a fake NAS in a temp directory. The "NAS" is
reached through `sh -c` instead of `ssh nas`, so offload and pull run the
same tar/verify path as production, end to end.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import shutil
import tempfile
import time
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("cold", Path(__file__).with_name("cold.py"))
cold = importlib.util.module_from_spec(spec)
sys.modules["cold"] = cold  # dataclasses look the module up while loading
spec.loader.exec_module(cold)

DAY = 86400


class ColdTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cold-test-"))
        self.home = self.tmp / "home"
        self.nas = self.tmp / "nas's share"  # apostrophe and space, as real share paths often have
        self.home.mkdir()
        self.nas.mkdir()
        self.cfg = cold.Config(
            home=self.home,
            roots=[cold.Root("logs"), cold.Root("models", "*.gguf")],
            idle_days=7,
            min_unit_bytes=10,
            max_sweep_bytes=10**9,
            remote_base=str(self.nas),
            mount_base=str(self.nas),
            transport=["sh", "-c"],
            state_dir=self.tmp / "state",
        )

    def pull(self, path):
        return cold.pull(self.cfg, path, by="test", reason="test needs it local")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, rel, files, age_days):
        """Create a unit (a dir of files, or one file when `files` is bytes) last used `age_days` ago."""
        path = self.home / rel
        stamp = time.time() - age_days * DAY
        if isinstance(files, bytes):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files)
            os.utime(path, (stamp, stamp))
            return path
        for name, data in files.items():
            f = path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            os.utime(f, (stamp, stamp))
        return path

    def test_idle_folder_moves_to_nas_and_leaves_a_link(self):
        unit = self.make("logs/route-1", {"a.bin": b"x" * 100, "sub/b.bin": b"y" * 50}, age_days=10)
        report = cold.sweep(self.cfg)
        self.assertEqual(report["moved"], ["logs/route-1"])
        self.assertTrue(unit.is_symlink())
        self.assertEqual(os.readlink(unit), str(self.nas / "logs/route-1"))
        self.assertEqual((unit / "sub/b.bin").read_bytes(), b"y" * 50)  # readable through the link
        self.assertEqual(cold.load_state(self.cfg)["units"]["logs/route-1"]["state"], "offloaded")
        self.assertFalse((self.nas / "logs/.cold-partial").exists())

    def test_sweeps_and_pulls_append_history_for_stats(self):
        unit = self.make("logs/route-8", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        self.pull(unit)
        lines = [json.loads(l) for l in (self.cfg.state_dir / "history.jsonl").read_text().splitlines()]
        self.assertEqual([l["event"] for l in lines], ["sweep", "pull"])
        self.assertEqual(lines[0]["offloaded_bytes"], 100)
        self.assertEqual(lines[0]["moved"], ["logs/route-8"])
        self.assertEqual(lines[1]["offloaded_bytes"], 0)
        self.assertGreater(lines[1]["disk_free_bytes"], 0)

    def test_single_file_unit(self):
        unit = self.make("models/big.gguf", b"m" * 200, age_days=30)
        self.make("models/notes.txt", b"t" * 200, age_days=30)  # not matching *.gguf
        report = cold.sweep(self.cfg)
        self.assertEqual(report["moved"], ["models/big.gguf"])
        self.assertTrue(unit.is_symlink())
        self.assertEqual(unit.read_bytes(), b"m" * 200)
        self.assertFalse((self.home / "models/notes.txt").is_symlink())

    def test_skips_recent_pinned_small_and_linked_units(self):
        self.make("logs/recent", {"a": b"x" * 100}, age_days=2)
        self.make("logs/pinned", {"a": b"x" * 100}, age_days=20)
        self.make("logs/tiny", {"a": b"x"}, age_days=20)
        (self.home / "logs/link").symlink_to(self.tmp)
        cold.pin(self.cfg, self.home / "logs/pinned", by="test", reason="keep local")
        report = cold.sweep(self.cfg)
        self.assertEqual(report["moved"], [])
        for name in ("recent", "pinned", "tiny"):
            self.assertFalse((self.home / "logs" / name).is_symlink(), name)

    def test_a_recent_read_of_any_file_keeps_the_whole_unit(self):
        unit = self.make("logs/route-2", {"old": b"x" * 100, "new": b"y" * 100}, age_days=20)
        now = time.time()
        os.utime(unit / "new", (now, now - 20 * DAY))  # read today, written long ago
        self.assertEqual(cold.sweep(self.cfg)["moved"], [])

    def test_sweep_respects_byte_budget_oldest_first(self):
        self.make("logs/older", {"a": b"x" * 100}, age_days=30)
        self.make("logs/newer", {"a": b"x" * 100}, age_days=10)
        self.cfg.max_sweep_bytes = 150
        self.assertEqual(cold.sweep(self.cfg)["moved"], ["logs/older"])

    def test_failed_verification_leaves_local_copy_untouched(self):
        unit = self.make("logs/route-3", {"a": b"x" * 100}, age_days=10)
        real = cold.manifest

        def corrupt(cfg, parent, name, on_nas, hashes=True):
            m = real(cfg, parent, name, on_nas, hashes)
            if on_nas and hashes:
                for v in m.values():
                    v[1] = "0" * 64
            return m

        cold.manifest = corrupt
        try:
            report = cold.sweep(self.cfg)
        finally:
            cold.manifest = real
        self.assertEqual(report["moved"], [])
        self.assertEqual(len(report["errors"]), 1)
        self.assertFalse(unit.is_symlink())
        self.assertEqual((unit / "a").read_bytes(), b"x" * 100)
        self.assertFalse((self.nas / "logs/route-3").exists())

    def test_pull_restores_a_real_folder_and_clears_the_nas_copy(self):
        unit = self.make("logs/route-4", {"a": b"x" * 100, "b/c": b"z" * 20}, age_days=10)
        cold.sweep(self.cfg)
        self.pull(unit / "b/c")  # any path inside the unit works
        self.assertFalse(unit.is_symlink())
        self.assertEqual((unit / "b/c").read_bytes(), b"z" * 20)
        self.assertFalse((self.nas / "logs/route-4").exists())
        self.assertEqual(cold.load_state(self.cfg)["units"]["logs/route-4"]["state"], "local")
        # Pulled means used: the next sweep must not send it straight back.
        self.assertEqual(cold.sweep(self.cfg)["moved"], [])

    def test_pull_of_a_local_unit_is_a_no_op(self):
        unit = self.make("logs/route-7", {"a": b"x" * 100}, age_days=1)
        self.assertEqual(self.pull(unit), "logs/route-7")
        self.assertFalse(unit.is_symlink())

    def test_dry_run_moves_nothing_and_honours_the_budget(self):
        self.make("logs/older", {"a": b"x" * 100}, age_days=30)
        self.make("logs/newer", {"a": b"x" * 100}, age_days=10)
        self.cfg.max_sweep_bytes = 150
        self.assertEqual(cold.sweep(self.cfg, dry_run=True)["moved"], ["logs/older"])
        self.assertFalse((self.home / "logs/older").is_symlink())

    def test_reading_on_the_nas_leaves_the_unit_there(self):
        # NAS-side scans (backup, antivirus) and batch jobs read in place; only `cold pull` brings data back.
        unit = self.make("logs/route-5", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        later = time.time() + 3600
        os.utime(self.nas / "logs/route-5/a", (later, os.stat(self.nas / "logs/route-5/a").st_mtime))
        cold.sweep(self.cfg)
        self.assertTrue(unit.is_symlink())
        self.assertEqual(cold.load_state(self.cfg)["units"]["logs/route-5"]["state"], "offloaded")

    def test_pull_and_pin_record_who_and_why(self):
        unit = self.make("logs/route-9", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        cold.pull(self.cfg, unit, by="training-job", reason="retrain the model on this archive")
        cold.pin(self.cfg, unit, by="alex", reason="reference drive")
        cold.pin(self.cfg, unit, on=False, by="alex", reason="done with it")
        lines = [json.loads(l) for l in (self.cfg.state_dir / "history.jsonl").read_text().splitlines()]
        self.assertEqual([(l["event"], l.get("by"), l.get("reason")) for l in lines[1:]], [
            ("pull", "training-job", "retrain the model on this archive"),
            ("pin", "alex", "reference drive"),
            ("unpin", "alex", "done with it"),
        ])
        self.assertEqual(lines[1]["unit"], "logs/route-9")
        self.assertEqual(lines[1]["bytes"], 100)

    def test_pull_and_pin_refuse_without_who_and_why(self):
        unit = self.make("logs/route-10", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        for blank in ("", "  "):
            with self.assertRaises(cold.ColdError):
                cold.pull(self.cfg, unit, by="alex", reason=blank)
            with self.assertRaises(cold.ColdError):
                cold.pin(self.cfg, unit, by=blank, reason="why")
        self.assertTrue(unit.is_symlink())
        with self.assertRaises(SystemExit):  # argparse: both flags are required on the CLI
            cold.main(["pull", str(unit), "--reason", "no name given"])

    def test_tick_starts_a_due_sweep_and_reports_errors_once(self):
        started = []
        fire = cold.tick(self.cfg, spawn=lambda: started.append(1))
        self.assertFalse(fire["fire"])
        self.assertEqual(started, [1])
        state = cold.load_state(self.cfg)
        state["last_sweep"] = {"at": time.time(), "errors": ["logs/x: verify failed"], "reported": False}
        cold.save_state(self.cfg, state)
        first = cold.tick(self.cfg, spawn=lambda: started.append(2))
        self.assertTrue(first["fire"])
        self.assertIn("logs/x", first["message"])
        self.assertEqual(started, [1])  # swept recently, so not due
        self.assertFalse(cold.tick(self.cfg, spawn=lambda: None)["fire"])

    def test_overlapping_roots_never_lose_files(self):
        # A root inside another root: the parent's unit and the child's units overlap. Whichever moves first,
        # the other must not be moved through or over its link, or the files are lost with errors 0.
        self.cfg.roots = [cold.Root("data"), cold.Root("data/big")]
        for rel in ("data/big/u1/f", "data/big/u2/f"):
            self.make(rel.rsplit("/", 1)[0], {"f": b"z" * 100}, age_days=30)
        cold.sweep(self.cfg)
        cold.sweep(self.cfg)
        for rel in ("data/big/u1/f", "data/big/u2/f"):
            self.assertEqual((self.home / rel).read_bytes(), b"z" * 100, rel)

    def test_units_are_only_direct_children_of_a_root(self):
        # load_config refuses such patterns; this guards code that builds a Config itself.
        self.make("logs/route-1/sub", {"a": b"x" * 100}, age_days=10)
        for pattern in ("**", "*/*", ".."):
            self.cfg.roots = [cold.Root("logs", pattern)]
            self.assertEqual([cold.rel_of(self.cfg, u) for u in cold.units(self.cfg)],
                             ["logs/route-1"] if pattern == "**" else [], pattern)

    def test_sweep_skips_a_unit_reached_through_a_link(self):
        real = self.make("elsewhere/route-1", {"a": b"x" * 100}, age_days=10).parent
        (self.home / "logs").symlink_to(real)
        self.assertEqual(cold.sweep(self.cfg)["moved"], [])
        self.assertFalse((real / "route-1").is_symlink())

    def test_sweep_skips_a_unit_that_resolves_into_the_share(self):
        unit = self.make("logs/route-1", {"a": b"x" * 100}, age_days=10)
        self.cfg.mount_base = str(self.home / "logs")  # a share mounted inside a root
        self.assertEqual(cold.sweep(self.cfg)["moved"], [])
        self.assertFalse(unit.is_symlink())

    def test_tick_message_points_to_help(self):
        self.make("logs/route-6", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        self.cfg.mount_base = str(self.tmp / "not-mounted")
        message = cold.tick(self.cfg, spawn=lambda: None)["message"]
        self.assertIn("cold status", message)
        self.assertIn("README", message)

    def test_tick_warns_once_a_day_when_offloaded_units_are_unreadable(self):
        self.make("logs/route-6", {"a": b"x" * 100}, age_days=10)
        cold.sweep(self.cfg)
        self.cfg.mount_base = str(self.tmp / "not-mounted")
        first = cold.tick(self.cfg, spawn=lambda: None)
        self.assertTrue(first["fire"])
        self.assertIn("isn't mounted", first["message"])
        self.assertFalse(cold.tick(self.cfg, spawn=lambda: None)["fire"])


class ConfigTest(unittest.TestCase):
    """Settings come from ~/.config/cold/config.json; a bad file is refused with a message that says what to fix."""

    GOOD = {
        "ssh_host": "nas",
        "nas_path": "/volume1/share/cold",
        "mount_path": "/Volumes/share/cold",
        "roots": [{"path": "dashcam-logs"}, {"path": "llm/models", "pattern": "*.gguf"}],
        "idle_days": 10,
        "min_unit_mb": 100,
        "max_sweep_gb": 50,
        "sweep_every_hours": 12,
    }

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cold-config-"))
        self.path = self.tmp / "config.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, data):
        self.path.write_text(data if isinstance(data, str) else json.dumps(data))
        return self.path

    def refused(self, data):
        with self.assertRaises(cold.ColdError) as caught:
            cold.load_config(self.write(data))
        return str(caught.exception)

    def test_loads_every_setting(self):
        cfg = cold.load_config(self.write(self.GOOD))
        self.assertEqual([(r.path, r.pattern) for r in cfg.roots], [("dashcam-logs", "*"), ("llm/models", "*.gguf")])
        self.assertEqual(cfg.transport, ["ssh", "nas"])
        self.assertEqual(cfg.remote_base, "/volume1/share/cold")
        self.assertEqual(cfg.mount_base, "/Volumes/share/cold")
        self.assertEqual(cfg.idle_days, 10)
        self.assertEqual(cfg.min_unit_bytes, 100 * 2**20)
        self.assertEqual(cfg.max_sweep_bytes, 50 * 2**30)
        self.assertEqual(cfg.sweep_every_hours, 12)
        self.assertEqual(cfg.source, self.path)

    def test_optional_settings_take_the_defaults(self):
        required = {k: self.GOOD[k] for k in ("ssh_host", "nas_path", "mount_path", "roots")}
        cfg, default = cold.load_config(self.write(required)), cold.Config()
        for name in ("idle_days", "min_unit_bytes", "max_sweep_bytes", "sweep_every_hours", "state_dir"):
            self.assertEqual(getattr(cfg, name), getattr(default, name), name)

    def test_missing_file_says_where_to_create_it(self):
        with self.assertRaises(cold.ColdError) as caught:
            cold.load_config(self.tmp / "absent.json")
        self.assertIn(str(self.tmp / "absent.json"), str(caught.exception))
        self.assertIn("README", str(caught.exception))

    def test_bad_json_names_the_file_and_line(self):
        message = self.refused('{\n  "ssh_host": "nas",\n  oops\n}')
        self.assertIn(str(self.path), message)
        self.assertIn("line 3", message)

    def test_missing_required_setting_is_named(self):
        message = self.refused({k: v for k, v in self.GOOD.items() if k != "nas_path"})
        self.assertIn("nas_path", message)

    def test_misspelled_setting_is_named(self):
        message = self.refused(dict(self.GOOD, idle_day=3))
        self.assertIn("idle_day", message)

    def test_wrong_types_and_values_are_refused(self):
        for key, bad in [("idle_days", "seven"), ("idle_days", 0), ("max_sweep_gb", True), ("min_unit_mb", 1e308),
                         ("ssh_host", ""), ("ssh_host", "nas -o ProxyCommand=x"), ("ssh_host", "-oProxyCommand=x"),
                         ("ssh_host", " nas "), ("nas_path", "/"), ("nas_path", "share/cold"), ("nas_path", "~/cold"),
                         ("mount_path", "/"), ("mount_path", "Volumes/share"),
                         ("roots", "dashcam-logs"), ("roots", []), ("roots", None), ("roots", [{"pattern": "*"}]),
                         ("roots", [{"path": "/abs"}]), ("roots", [{"path": "."}]), ("roots", [{"path": "../other"}]),
                         ("roots", [{"path": "a/../.."}]), ("roots", [{"path": "a/./b"}])]:
            with self.subTest(key=key, bad=bad):
                self.assertIn(key, self.refused(dict(self.GOOD, **{key: bad})))

    def test_nan_and_infinity_are_refused_cleanly(self):
        good = json.dumps(self.GOOD)[:-1]
        for key, literal in [("idle_days", "NaN"), ("max_sweep_gb", "Infinity"), ("min_unit_mb", "-Infinity")]:
            with self.subTest(key=key):
                self.assertIn(key, self.refused(f'{good}, "{key}": {literal}}}'.replace(f'"{key}": {self.GOOD[key]}, ', "")))

    def test_patterns_that_reach_outside_one_level_are_refused(self):
        for pattern in ("", "**", "a/*", "../*", ".", ".."):
            with self.subTest(pattern=pattern):
                self.assertIn("pattern", self.refused(dict(self.GOOD, roots=[{"path": "x", "pattern": pattern}])))

    def test_roots_that_overlap_are_refused(self):
        for paths in (["data", "data/big"], ["data/big", "data"], ["data", "data/"], ["a/b", "a//b/c"]):
            with self.subTest(paths=paths):
                self.assertIn("overlap", self.refused(dict(self.GOOD, roots=[{"path": p} for p in paths])))
        cfg = cold.load_config(self.write(dict(self.GOOD, roots=[{"path": "data"}, {"path": "data-old"}])))
        self.assertEqual([r.path for r in cfg.roots], ["data", "data-old"])

    def test_root_paths_are_normalized(self):
        cfg = cold.load_config(self.write(dict(self.GOOD, roots=[{"path": "a//b/"}], mount_path="~/mnt/")))
        self.assertEqual(cfg.roots[0].path, "a/b")
        self.assertEqual(cfg.mount_base, str(Path.home() / "mnt"))

    def test_config_flag_works_after_the_command_too(self):
        self.write("not json")
        for argv in (["--config", str(self.path), "status"], ["status", "--config", str(self.path)]):
            err = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(err):
                self.assertEqual(cold.main(argv), 1)
                self.assertIn(str(self.path), err.getvalue())

    def test_cli_reports_a_bad_config_and_exits_1(self):
        self.write("not json")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cold.main(["--config", str(self.path), "status"]), 1)
        self.assertTrue(err.getvalue().startswith("cold: "), err.getvalue())
        self.assertIn(str(self.path), err.getvalue())


if __name__ == "__main__":
    unittest.main()
