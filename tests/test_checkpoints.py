"""Default checkpoint naming and end-to-end persistence regressions."""
import contextlib
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

from amb.__main__ import main
from amb import REGISTRY


@unittest.skipIf(torch is None, "PyTorch not installed")
class CheckpointTests(unittest.TestCase):
    def test_names_include_effective_config_and_time(self):
        from amb.runner import default_checkpoint_path
        stamp = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)
        settings = {
            "tasks": ["copy", "reverse"], "model_name": "gru",
            "model_config": {"width": 16},
            "dataset": {"seed": 42},
            "training": {"steps": 5, "batch_size": 2, "lr": 0.0003, "seed": 42},
        }
        name = default_checkpoint_path(settings, "configs/my config.json", started_at=stamp)
        self.assertEqual(name.parent, Path("weights"))
        self.assertRegex(name.name, r"^copy-reverse__gru__my-config-s5-b2-lr0\.0003-seed42-[0-9a-f]{12}__20260102T030405123456Z\.pt$")
        self.assertEqual(name, default_checkpoint_path(settings, "configs/my config.json", started_at=stamp))
        for key, value in (("model_config", {"width": 32}),
                           ("dataset", {"seed": 43}), ("tasks", ["mqar"])):
            changed = deepcopy(settings)
            changed[key] = value
            self.assertNotEqual(name, default_checkpoint_path(changed, "configs/my config.json", started_at=stamp))
        self.assertNotEqual(name, default_checkpoint_path(settings, "configs/my config.json",
                                                         started_at=stamp + timedelta(microseconds=1)))
        all_tasks = {**settings, "tasks": list(REGISTRY)}
        self.assertTrue(default_checkpoint_path(all_tasks, "default.json", started_at=stamp).name.startswith("all120__"))
        core_tasks = {**settings, "tasks": [k for k, v in REGISTRY.items() if v.core]}
        self.assertTrue(default_checkpoint_path(core_tasks, "default.json", started_at=stamp).name.startswith("core40__"))
        custom = {**settings, "tasks": ["custom/" + "a" * 200, "b", "c", "d"]}
        path = default_checkpoint_path(custom, "config.json", "custom-weights", started_at=stamp)
        self.assertEqual(path.parent, Path("custom-weights"))
        self.assertLess(len(path.name), 255)
        self.assertNotIn("/", path.name)

    def test_automatic_weights_and_checkpoint_metadata(self):
        from amb.runner import load_checkpoint
        config = json.loads(Path("configs/default.json").read_text())
        config["size_range"] = [2, 4]
        config["tasks"] = ["copy"]
        config["splits"]["train"]["num_samples"] = 4
        config["splits"]["test"]["num_samples"] = 2
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            cfg = base / "small.json"
            cfg.write_text(json.dumps(config))
            try:
                os.chdir(base)
                args = ["train", "--model", "gru", "--config", str(cfg),
                        "--steps", "1", "--batch-size", "2", "--device", "cpu",
                        "--model-args", '{"width":16,"layers":1,"max_context":256}']
                with contextlib.redirect_stdout(io.StringIO()) as stream:
                    main(args)
                files = list((base / "weights").glob("*.pt"))
                self.assertEqual(len(files), 1)
                checkpoint = files[0]
                self.assertTrue(checkpoint.name.startswith("copy__gru__small-s1-b2-lr0.0003-seed42-"))
                self.assertIn("checkpoint=weights/", stream.getvalue())
                raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertEqual(raw["training_config"]["tasks"], ["copy"])
                self.assertEqual(raw["training_config"]["training"]["steps"], 1)
                self.assertEqual(raw["training_config"]["model_config"]["width"], 16)
                self.assertEqual(raw["training_config"]["dataset"]["size_range"], [2, 4])
                self.assertEqual(raw["source_config"], str(cfg))
                self.assertTrue(raw["started_at_utc"].endswith("+00:00"))
                load_checkpoint(checkpoint, "gru")
                with contextlib.redirect_stdout(io.StringIO()) as report:
                    main(["eval", "--model", "gru", "--checkpoint", str(checkpoint),
                          "--config", str(cfg), "--device", "cpu", "--count", "1",
                          "--max-new-tokens", "1"])
                self.assertEqual(json.loads(report.getvalue())["splits"]["test"]["micro"]["n"], 1)
                # Explicit path still works and creates intermediate folders.
                with contextlib.redirect_stdout(io.StringIO()):
                    main(args + ["--checkpoint", "custom/exact.pt"])
                self.assertTrue((base / "custom/exact.pt").is_file())
                with contextlib.redirect_stdout(io.StringIO()):
                    main(args + ["--weights-dir", "alternate"])
                self.assertEqual(len(list((base / "alternate").glob("*.pt"))), 1)
                # A repeated explicit path must not overwrite weights.
                before = (base / "custom/exact.pt").read_bytes()
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(args + ["--checkpoint", "custom/exact.pt"])
                self.assertEqual((base / "custom/exact.pt").read_bytes(), before)
            finally:
                os.chdir(original)
