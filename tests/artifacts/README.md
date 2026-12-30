# Test artifacts

| File | Produced by |
|---|---|
| `test_results.txt` | Python unittest discovery output (including skipped tests and their reasons). |
| `config_smoke.txt` | Configuration smoke test: sample generation and tokenization across all IID/OOD splits. |
| `model_smoke.txt` | CLI smoke run: model discovery, short CPU training, checkpoint creation/load, and prompt-only evaluation. |

These are execution logs, separate from the test source files in `tests/`. The smoke-test weights are created in temporary directories and cleaned up; training runs outside tests save weights in `weights/`.

Regenerate the logs from the repository root:

```bash
python -m unittest discover -s tests -v > tests/artifacts/test_results.txt 2>&1
python -m tests.run_smoke
```
