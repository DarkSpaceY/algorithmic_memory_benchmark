"""Regenerate configuration and model CLI smoke logs in tests/artifacts/."""
import contextlib
import json
import os
from pathlib import Path
import tempfile

from amb.__main__ import main
from amb.dataset import from_config


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "tests" / "artifacts"
CONFIG = ROOT / "configs" / "default.json"


def config_smoke():
    config = json.loads(CONFIG.read_text())
    with (ARTIFACTS / "config_smoke.txt").open("w") as out:
        for split in config["splits"]:
            ds = from_config(CONFIG, split)
            count = min(len(ds), 2 * len(ds.tasks))
            maximum = max(len(ds[i]["input_ids"]) for i in range(count))
            print(f"{split}: configured={len(ds)} tasks={len(ds.tasks)} "
                  f"checked={count} max_tokens_in_sample={maximum}", file=out)


def model_smoke():
    config = json.loads(CONFIG.read_text())
    config["size_range"] = [2, 4]
    config["tasks"] = ["copy"]
    for split, count in (("train", 4), ("test", 2), ("iid_length", 2)):
        config["splits"][split]["num_samples"] = count
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as temp, (ARTIFACTS / "model_smoke.txt").open("w") as out:
        try:
            os.chdir(temp)
            Path("smoke.json").write_text(json.dumps(config))
            with contextlib.redirect_stdout(out):
                print("CPU smoke test; one training step and two evaluation samples per split.")
                main(["models"])
                for name in ("tiny_transformer", "gru"):
                    before = set(Path("weights").glob("*.pt"))
                    print(f"\nModel: {name}")
                    main(["train", "--model", name, "--config", "smoke.json",
                          "--steps", "1", "--batch-size", "2", "--max-context", "256",
                          "--device", "cpu"])
                    created = set(Path("weights").glob("*.pt")) - before
                    assert len(created) == 1
                    checkpoint = created.pop()
                    print("Automatic checkpoint:", checkpoint)
                    main(["evaluate", "--model", name, "--checkpoint", str(checkpoint),
                          "--config", "smoke.json", "--split", "test", "iid_length",
                          "--count", "2", "--max-new-tokens", "4", "--device", "cpu"])
                print("Smoke run complete; temporary weights are removed on exit.")
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    config_smoke()
    model_smoke()
