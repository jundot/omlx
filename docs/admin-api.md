# Admin API

The admin API under `/admin/api/` manages a running oMLX server: settings, models, downloads, quantization, benchmarks, and serving stats. The web UI and the macOS app use the same endpoints. It stays available when the server runs without the web UI (`omlx serve --headless`), so scripts and other clients can control the server the same way.

## Authentication

Send the main API key as a Bearer token:

```bash
curl -H "Authorization: Bearer $OMLX_API_KEY" http://127.0.0.1:8000/admin/api/stats
```

- Only the main API key is accepted. Sub keys are for the inference API (`/v1/*`) and get 401 here. Rejected keys are logged by fingerprint, never in plain text.
- `POST /admin/api/models/{model_id}/load` and `POST /admin/api/models/{model_id}/import-mtplx` also accept sub keys.
- Browsers use a session cookie instead. `POST /admin/api/login` with `{"api_key": "...", "remember": false}` sets `omlx_admin_session`, valid for 24 hours, or 30 days with `"remember": true`. `POST /admin/api/logout` clears it.
- With "Disable all authentication" (`skip_api_key_verification`) enabled and a loopback-only bind, admin requests need no credentials. "Allow inference without API key" (`allow_unauthenticated_inference`) does not affect admin authentication.
- Failed authentication returns 401 with a JSON `detail`. A browser request without credentials (`Accept: text/html`) is redirected to the `/admin` login page instead, except in headless mode, where there is no login page.

## Full route list

`GET /openapi.json` and the Swagger page at `GET /docs` list every route with its query parameters and request body schema. Response bodies are plain JSON objects that the schema does not describe yet; the endpoints below show what they hold.

## Endpoints

### Server and settings

| Endpoint | Description |
|---|---|
| `GET /admin/api/server-info` | Host, port, server aliases, install method, and whether MLX lacks the NAX kernels this Mac can use |
| `GET /admin/api/global-settings` | All global settings |
| `GET /admin/api/global-settings/defaults` | Default values for the settings form |
| `POST /admin/api/global-settings` | Partial update with flat fields, for example `{"max_concurrent_requests": 16}`. `runtime_applied` in the response lists the changes that took effect without a restart. Re-discovery of changed model directories reports `settings_pending` and `settings_error` like `POST /admin/api/reload` |
| `POST /admin/api/server/restart` | Restart, only when the server runs under a supervisor (the macOS app or `brew services`) |
| `POST /admin/api/sub-keys`, `DELETE /admin/api/sub-keys` | Create or remove sub keys |

### Status and logs

| Endpoint | Description |
|---|---|
| `GET /admin/api/stats?scope=session\|alltime&model=` | Request and token counters, speeds, cache use, and loaded models |
| `GET /admin/api/activity` | Loaded models and their live activity, cheap enough for frequent polling |
| `POST /admin/api/stats/clear`, `POST /admin/api/stats/clear-alltime` | Reset session or all-time counters |
| `GET /admin/api/usage?range=&model=` | Local usage history, see [usage-analytics.md](usage-analytics.md) |
| `GET /admin/api/logs?lines=&file=` | Tail of the server log |
| `GET /admin/api/device-info` | Chip, GPU cores, and memory |
| `POST /admin/api/ssd-cache/clear`, `POST /admin/api/hot-cache/clear` | Clear the SSD or in-memory KV cache |
| `POST /admin/api/hot-cache/clear?model_id=` | Clear one loaded model's in-memory KV cache and keep the other models' cached prefixes. For an unloaded model whose cache was kept, drop the kept cache. `404` if there is neither |

Inference responses (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`) carry the engine request id in the `X-oMLX-Request-ID` header. Streaming responses send it before prefill starts, so a client can find its request in the `waiting` and `prefilling` rows of `activity` by `request_id` while it waits. A `/v1/completions` request with a list of prompts has no single id and gets no header.

The same endpoints accept an `X-oMLX-Cache-Store: off` request header. The request still reuses any cached prefix, but its own prompt and output are not stored in the hot or SSD cache, so one-shot calls such as summaries do not evict prefixes that other requests reuse. Other values, or no header, keep the default behavior. Anthropic `cache_control` blocks and HTTP `Cache-Control` headers do not change what the engine stores.

Send `X-oMLX-Cache: off` on the same endpoints to skip both reading and writing the oMLX prefix cache for one request. This takes precedence over `X-oMLX-Cache-Store`. Other requests can still reuse existing prefixes. Only `off` (case-insensitive) changes the behavior. The header does not control separate engine or image caches or guarantee identical output across requests. A model served by Splash 1.3.2 or later reads nothing from Splash's prefix cache for the request, but Splash still stores the prompt.

### Models

| Endpoint | Description |
|---|---|
| `GET /admin/api/models` | Discovered models with load state, size, and settings |
| `POST /admin/api/models/{model_id}/load`, `.../unload` | Load or unload a model |
| `POST /admin/api/models/{model_id}/requests/{request_id}/abort` | Stop one waiting, prefilling, or generating request and keep the model loaded |
| `POST /admin/api/reload` | Rescan the model directories. `settings_pending` lists models that were discovered but whose initial settings could not be saved; `settings_error` gives the reason |
| `PUT /admin/api/models/{model_id}/settings` | Update per-model settings (sampling, context, aliases, acceleration) |
| `POST /admin/api/models/{model_id}/settings/reset` | Reset per-model settings |
| `GET`, `POST /admin/api/models/{model_id}/settings/optimal` | List or apply benchmarked optimal settings |
| `POST /admin/api/models/{model_id}/settings/recipe` | Apply a shared settings recipe |
| `GET /admin/api/models/{model_id}/lora-adapters` | List LoRA adapters in the model folders, each with why it does not fit this model |
| `GET`, `POST /admin/api/models/{model_id}/profiles`, `PUT`, `DELETE .../profiles/{name}`, `POST .../profiles/{name}/apply` | Per-model profiles |
| `GET`, `POST /admin/api/profile-templates`, `PUT`, `DELETE .../{name}` | Global profile templates |

`max_concurrent_requests` in a model's settings limits how many requests that model works on at once, and overrides the global limit for it. `null` (the default) uses the global limit. A change applies to a loaded model right away, and requests that are already generating finish normally. Splash models use the Splash setting instead, and a model served by a cluster uses the decode concurrency of its deployment. The Transformers engine and diffusion models do not use this limit.

`POST /v1/models/{model_id}/load` and `/unload` do the same as the admin load and unload, and accept the main key or a sub key. They also accept a model alias, but not an exposed profile, which runs on its base model's engine.

Both unload endpoints accept `?keep_cache=true`. The weights are unloaded, but the model's prefix cache is kept and reattached when the same model loads again with the same cache settings, so its first request after the reload does not re-prefill the shared prefix. In shared mode the kept hot cache stays in the shared hot cache budget and is evicted with every other entry. Drop it with `POST /admin/api/hot-cache/clear?model_id=`.

Without `keep_cache`, every unload follows the model's `keep_hot_cache_on_unload` setting, which applies when `hot_cache_mode` is `per_model`. `?keep_cache=false` drops the cache of that one unload.

`hot_cache_mode` in `POST /admin/api/global-settings` is `shared` (default) or `per_model`. Changing it unloads all models. In `per_model` mode each model has its own hot cache, `hot_cache_max_size` is the default limit, and a model's own `hot_cache_max_size` (`null` for the default, `"0"` for off) replaces it without a reload. The memory guard still counts all hot caches together, and under memory pressure it frees the caches of unloaded models first. `runtime_cache` in `GET /admin/api/stats` returns the `mode`, and its `models` include unloaded models whose cache was kept, with `state` `kept`. `GET /admin/api/models` returns the kept size as `kept_hot_cache_bytes`.

In `GET /admin/api/models` and `GET /v1/models/status`, `source_repo_id` is the Hugging Face repo id (`org/repo`) of a model found in the Hub cache or in an `<org>/<repo>` folder under a model directory, and `null` for a flat local folder.

A discovery still succeeds when its initial model settings cannot be saved: the model stays registered, the response keeps `status: "ok"`, and `settings_pending` lists the affected model IDs. `settings_error` is `null` when nothing is pending.

### Downloads and uploads

| Endpoint | Description |
|---|---|
| `GET /admin/api/hf/search?q=&model_format=`, `GET /admin/api/hf/recommended?model_format=` | Search Hugging Face, or list trending and popular repos; `model_format` is `mlx` (default), `gguf` or `all` |
| `GET /admin/api/hf/model-info?repo_id=` | A model card, with per-file download hints: `required`, `preselected`, `group` (split GGUF), `mmproj` (paired projector) and `local` |
| `GET /admin/api/hf/recommendations` | oQ builds that fit this Mac's memory guard and Metal limit, grouped as best match, bigger, more bits, faster, and builds that need a higher limit |
| `POST /admin/api/hf/download` | Start a download, `{"repo_id": "mlx-community/..."}`; `"files": [...]` fetches only those repo paths. One download runs per repo |
| `GET /admin/api/hf/tasks` | Download progress |
| `POST /admin/api/hf/cancel/{task_id}`, `POST .../retry/{task_id}`, `DELETE .../task/{task_id}` | Cancel, retry, or remove a task |
| `GET /admin/api/hf/models`, `DELETE /admin/api/hf/models/{model_name}` | List or delete downloaded models; a GGUF lists and deletes per file |
| `/admin/api/ms/...` | The same for ModelScope |
| `/admin/api/upload/...` | Upload oQ models to Hugging Face |

### Quantization

| Endpoint | Description |
|---|---|
| `GET /admin/api/oq/models`, `GET /admin/api/oq/estimate?model_path=&oq_level=` | Candidate models and size estimate |
| `POST /admin/api/oq/start` | Start oQ, `{"model_path": "...", "oq_level": ...}`. See [oQ_Quantization.md](oQ_Quantization.md) |
| `GET /admin/api/oq/tasks`, `POST .../cancel/{task_id}`, `DELETE .../task/{task_id}` | Progress, cancel, remove |

### Benchmarks

| Endpoint | Description |
|---|---|
| `POST /admin/api/bench/start`, `GET .../{bench_id}/results`, `POST .../{bench_id}/cancel` | Throughput benchmark; a start while one runs is queued (`"status": "queued"`). Other requests wait until the run is over, `"hold_other_requests": false` turns this off |
| `GET /admin/api/bench/active`, `DELETE /admin/api/bench/queue/{queue_id}` | Active run plus waiting queue; remove one queued request by its id |
| `GET /admin/api/bench/{bench_id}/stream` | Server-sent events for the same run |
| `/admin/api/bench/context/...` | Long-context benchmark, same pattern |
| `/admin/api/bench/accuracy/...` | Accuracy benchmark queue |
| `/admin/api/bench/ane-tune/...` | ANE prefill tuning |

Cluster endpoints are described in [distributed-cluster.md](experimental/distributed-cluster.md), and the Prefill Accelerator endpoints in [prefill-accelerator.md](experimental/prefill-accelerator.md).

## Long-running tasks

Downloads, oQ, uploads, and benchmarks run in the background. The start call returns a task or benchmark ID right away — a throughput start that arrives while one is running returns `{"status": "queued"}` and runs after it; poll the matching `tasks` or `results` endpoint (benchmarks also offer an SSE `stream`), and use `cancel` to stop. The web UI polls downloads every 500 ms and stats every 500 ms while the dashboard is open; scripts rarely need anything that fast.

## Examples

```bash
export OMLX=http://127.0.0.1:8000
export AUTH="Authorization: Bearer $OMLX_API_KEY"

# Loaded models and serving stats
curl -s -H "$AUTH" "$OMLX/admin/api/stats"

# Load a model
curl -s -X POST -H "$AUTH" "$OMLX/admin/api/models/Qwen3-8B-4bit/load"

# Change a setting at runtime
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"max_concurrent_requests": 16}' "$OMLX/admin/api/global-settings"

# Download a model and watch progress
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"repo_id": "mlx-community/Qwen3-8B-4bit"}' "$OMLX/admin/api/hf/download"
curl -s -H "$AUTH" "$OMLX/admin/api/hf/tasks"
```
