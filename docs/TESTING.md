# Testing

## Where tests live

| Folder | Covers | Runner |
|---|---|---|
| `tests/` | Server, engines, caches, model patches, oQ, cluster | pytest |
| `tests/integration/` | Running servers and real checkpoints | pytest, opt-in |
| `apps/omlx-web/tests/` | Web UI, in Python and in `*.test.cjs` scripts | pytest, `node --test` |
| `apps/omlx-mac/Tests/python/` | macOS app parts that Python can drive | pytest |
| `apps/omlx-mac/Tests/oMLXTests/` | macOS app | xcodebuild |
| `apps/omlx-cuda-helper/tests/` | Linux Prefill Accelerator helper | pytest |

Tests in `tests/` must not import from `apps/`. CI deletes `apps/` after the main run, then checks that the server still collects its tests and starts in API-only mode.

## Running tests

Run the tests for the code you changed first, then the default suite.

```bash
python -m pytest tests/test_scheduler.py    # the area you changed
python -m pytest                            # default suite
cd apps/omlx-web/tests && node --test       # web UI scripts
```

The default suite runs every pytest folder above. It skips tests marked `slow`, which load real models, and `integration`, which need a running server. Select them with `-m slow` or `-m integration`, and read the test file for the model or environment variable it needs.

The macOS app tests run with Xcode. Add `-only-testing:oMLXTests/<TestClass>` to run one class.

```bash
xcodebuild -project apps/omlx-mac/oMLX.xcodeproj -scheme oMLX -destination 'platform=macOS' test
```

`ServerProcessIntegrationTests` start a real server only with `TEST_RUNNER_OMLX_INTEGRATION=1`. Also set `TEST_RUNNER_OMLX_PYTHON_OVERRIDE` to a Python with the oMLX dependencies, `TEST_RUNNER_PYTHONPATH` to the repository root and `apps/omlx-web`, and `TEST_RUNNER_OMLX_BASE_PATH` to a new empty folder, so the tests never start your own server.

## What skips where

| Tests | Skip unless |
|---|---|
| Custom kernel tests | The kernels are built with `make kernels`. CI does not build them. |
| NAX kernel tests | The GPU has tensor units (M5). |
| Transformers engine tests | PyTorch with MPS is installed. |
| CUDA cases in `apps/omlx-cuda-helper/tests/` | CUDA is available. On a Mac the other cases run the helper stages on Metal. |

## CI

PRs and pushes to `main` run the default suite on Python 3.11 with three workers, then the web UI script tests, the API-only server check, and the macOS app build and tests. A daily run, which can also be started by hand, covers Python 3.11, 3.12 and 3.13. Each run lists the 50 slowest tests and uploads `test-results.xml`.

Workers take whole test files. A test that keeps the GPU busy for seconds can hit the Metal GPU timeout while other workers use the GPU. When CI reports `kIOGPUCommandBufferCallbackErrorTimeout` for a test, add it to `_GPU_SERIAL_TESTS` in `tests/conftest.py`, which runs those tests on one worker.

## Writing tests

The general test rules are in `AGENTS.md`. In this repository:

- Build tiny random-weight models from a config. Tests in the default suite never download model weights.
- Reuse the fixtures in `tests/conftest.py`, such as `mock_model`, `mock_tokenizer`, `sample_request_factory`, `tmp_cache_dir`, `write_gguf` and `mock_cluster_ssh`. The autouse `cluster_home` fixture gives each test its own cluster folder.
- Check a kernel or fused path against the plain path on the same inputs, bit for bit when the kernel is meant to be exact.
- Keep recorded reference outputs in `tests/fixtures/`, next to the `record_*.py` script that writes them.

## Special cases

- **Prefill Accelerator contract.** `tests/test_prefill_helper.py` compares each family's arrays with `tests/fixtures/prefill_contract/<family>/`. When the arrays change on purpose, raise the adapter's `contract` and record again with `python tests/fixtures/record_prefill_contract.py <family> --force`. Linux helpers are then refused for that family until their own contract is raised.
- **mlx-lm or mlx-vlm pin changes.** Run `tests/test_vlm_batch_kv_capacity.py`. It compares the patched batch cache with the installed, unpatched one.
- **Cluster mesh.** No test crosses a cable. Check changes to mesh setup on three Macs cabled as a mesh.

## Real-model checks

Unit tests do not replace a real-model check for inference or cache changes. Start the server on a free port with its own `--base-path`. Compare `main` and your branch with the same model, prompt, sampling and cache state, and say what remains untested.

For named LoRA adapters, choose prompts that produce different answers on the base model and each static adapter. Alternate and overlap requests on the same server, including streaming and cancellation. Compare each route with its own control at the same cache depth. After a restart, check that unchanged weights reuse cached tokens and that replacing an adapter under the same name invalidates its prefixes.
