import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from amb.__main__ import main
from amb.models import register_model, MODEL_REGISTRY

try:
    import torch
except ImportError:
    torch = None


class RegistryTests(unittest.TestCase):
    def test_duplicate_name_rejected(self):
        name = "test_duplicate"
        try:
            @register_model(name)
            class TestModel:
                pass
            with self.assertRaisesRegex(ValueError, "duplicate"):
                register_model(name)(TestModel)
        finally:
            MODEL_REGISTRY.pop(name, None)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_auto_discovery_new_file(self):
        import sys
        import amb.models as models
        with tempfile.TemporaryDirectory() as temp:
            # Add a public module to the package search path without touching
            # registry or CLI source; discovery must find it automatically.
            Path(temp, "temporary_test_model.py").write_text(
                'from . import register_model\n'
                '@register_model("temporary_test_model")\n'
                'class NewModel:\n'
                '    def __init__(self): self.config = {}\n'
            )
            models.__path__.append(temp)
            try:
                self.assertIn("temporary_test_model", models.discover_models())
                self.assertEqual(models.create_model("temporary_test_model").config, {})
            finally:
                models.__path__.remove(temp)
                MODEL_REGISTRY.pop("temporary_test_model", None)
                sys.modules.pop("amb.models.temporary_test_model", None)
                if hasattr(models, "temporary_test_model"):
                    delattr(models, "temporary_test_model")

    def test_cli_data_and_help(self):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            main(["sample", "--tasks", "copy", "--count", "1"])
        self.assertEqual(json.loads(stream.getvalue())["task"], "copy")
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            main(["sample", "--tasks", "core", "--count", "1"])
        self.assertIn("task", json.loads(stream.getvalue()))


@unittest.skipIf(torch is None, "PyTorch not installed")
class ModelCLITests(unittest.TestCase):
    def test_discovery_and_causality(self):
        from amb.models import list_models, create_model, discover_models
        torch.set_num_threads(1)
        self.assertTrue({"gru", "tiny_transformer"}.issubset(list_models()))
        self.assertEqual(discover_models(), discover_models())
        for name in ("gru", "tiny_transformer"):
            kwargs = {"width": 16, "layers": 1, "max_context": 32}
            if name == "tiny_transformer":
                kwargs["heads"] = 2
            model = create_model(name, **kwargs).eval()
            x = torch.randint(0, 262, (2, 8))
            y = x.clone()
            y[:, 4:] = (y[:, 4:] + 1) % 262
            with torch.no_grad():
                logits = model(x)
                self.assertEqual(tuple(logits.shape), (2,8,262))
                self.assertTrue(torch.allclose(logits[:, :4], model(y)[:, :4], atol=1e-6))
        with self.assertRaisesRegex(ValueError, "unknown model"):
            create_model("does_not_exist")

    def test_train_evaluate_checkpoints_and_multiple_splits(self):
        from amb.runner import load_checkpoint
        torch.set_num_threads(1)
        config = json.loads(Path("configs/default.json").read_text())
        config["size_range"] = [2, 4]
        config["tasks"] = ["copy"]
        config["splits"]["train"]["num_samples"] = 4
        config["splits"]["test"]["num_samples"] = 2
        config["splits"]["iid_length"]["num_samples"] = 2
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            cfg = base/"config.json"
            cfg.write_text(json.dumps(config))
            for name in ("gru", "tiny_transformer"):
                ckpt = base/(name+".pt")
                output = base/(name+".json")
                model_args = {"width": 16, "layers": 1, "max_context": 256}
                if name == "tiny_transformer": model_args["heads"] = 2
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["train", "--model", name, "--config", str(cfg),
                          "--steps", "1", "--batch-size", "2", "--device", "cpu",
                          "--model-args", json.dumps(model_args), "--checkpoint", str(ckpt)])
                    main(["eval", "--model", name, "--checkpoint", str(ckpt),
                          "--config", str(cfg), "--split", "test", "iid_length",
                          "--count", "2", "--max-new-tokens", "2", "--device", "cpu",
                          "--output", str(output)])
                report = json.loads(output.read_text())
                self.assertEqual(report["model"], name)
                self.assertFalse(report["untrained"])
                self.assertEqual(set(report["splits"]), {"test", "iid_length"})
                self.assertEqual(report["splits"]["test"]["micro"]["n"], 2)
                other = "gru" if name == "tiny_transformer" else "tiny_transformer"
                with self.assertRaisesRegex(ValueError, "does not match"):
                    load_checkpoint(ckpt, other)
                self.assertTrue(ckpt.exists())
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                main(["evaluate", "--model", "gru", "--untrained", "--config", str(cfg),
                      "--count", "1", "--max-new-tokens", "1", "--device", "cpu"])
            self.assertTrue(json.loads(stream.getvalue())["untrained"])

    def test_legacy_transformer_checkpoint(self):
        from amb.models import create_model
        from amb.runner import load_checkpoint
        model = create_model("tiny_transformer", width=16, heads=2, layers=1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"old.pt"
            torch.save({"config": model.config, "state_dict": model.state_dict()}, path)
            loaded = load_checkpoint(path, "tiny_transformer")
            self.assertEqual(model.config, loaded.config)
            self.assertTrue(all(torch.equal(v, loaded.state_dict()[k]) for k,v in model.state_dict().items()))
