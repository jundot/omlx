# Distributed inference across Macs

Status: experimental, source-build preview

oMLX can run one downloaded MLX model across two unequal-memory Macs while
preserving its existing OpenAI-compatible API. The first implementation uses
contiguous pipeline stages: each rank loads only its assigned transformer
layers, while rank zero remains the API coordinator.

The implementation currently provides:

- read-only Thunderbolt, RDMA interface, IP, route, memory, and runtime probes;
- prompt-free SSH trust-on-first-use: new peer aliases are recorded in the
  user's `known_hosts`, while changed keys are still refused;
- exact oMLX, MLX, MLX-LM, cluster-protocol, remote model-path, and bounded
  model-manifest preflight (config/tokenizer metadata plus weight headers);
- safetensors-header planning across unequal memory budgets;
- bounded per-rank MLX compute and collective calibration, followed by
  performance-aware shard rebalancing when every rank reports valid results;
- Ring, JACCL, and JACCL Ring launch through MLX's official launcher;
- isolated rank processes, deterministic plan agreement, and hard group teardown;
- rank-local shard loading and KV caches, including Nemotron-H hybrid-cache support;
- interactive, balanced, and throughput execution profiles with headroom-aware
  concurrency, prefill, coalesced-batch, prompt-cache, and KV limits;
- native MLX-LM asynchronous next-token dispatch, multi-connection Ring tuning,
  cache affinity, and a capability-gated experimental token-only output path;
- completion, streaming, usage, disconnect cancellation, and error propagation
  through the normal oMLX engine interface;
- a Cluster dashboard on every Mac with a full live shard map, local-rank
  highlighting, memory headroom, rank-local KV ownership, TTFT, prefill tok/s,
  per-request and aggregate decode tok/s, pipeline utilization, prompt-cache hit
  rate, measured collective bandwidth, predicted stage time, active requests,
  and cumulative token counts.

oMLX does not enable RDMA without approval, overwrite changed SSH host keys, or
install login credentials without pairing. Those remain explicit administrator
actions. A new hostname or link address is recorded using OpenSSH's
``accept-new`` policy so setup never pauses for a terminal prompt.

## Architecture

```text
OpenAI client
     |
     v
oMLX API + tokenizer/chat template (coordinator Mac)
     |
     v
DistributedBatchedEngine
     |
     v
private rank-0 MLX-LM HTTP endpoint (127.0.0.1, random port)
     |
     v
MLX pipeline group ───────── Thunderbolt RDMA / JACCL ───────── rank 1
  late layers + KV                                             early layers + KV
```

The cluster runtime lives outside oMLX's main MLX scheduler process. This keeps
the existing API adapters and model lifecycle intact while allowing MLX-LM to
own its distributed batch generator and prompt cache. A launcher or rank
failure tears down the job; oMLX never silently falls back to a local full-model
load.

KV cache stays on the rank that owns the corresponding layers. Centralizing KV
on one Mac would add a network read/write to every layer and generated token,
so it is not the default.

Each inference rank and synthetic performance worker also holds a kernel-owned
`flock` lease for the device. The lease releases automatically on crash or
SIGKILL, so it prevents cross-process races without creating a stale-lock
recovery problem.

## Requirements

On every Mac:

1. Run the same oMLX build and matching MLX/MLX-LM versions.
2. Keep the downloaded model at the same absolute path.
3. Enable Remote Login and use key-based SSH for the coordinator account.
4. Pair the Macs in oMLX. The first connection records a new hostname or
   Thunderbolt address without prompting; an identity change is still refused.
5. For JACCL, configure Thunderbolt RDMA outside oMLX and confirm `rdma_ctl
   status` and `ibv_devices` report the link.

With three or more Macs, JACCL needs a direct RDMA link between every pair.
The cables do not have to share a subnet. Each rank is launched with the
address it shares with rank zero, and rank zero accepts the launch connections
on every one of those addresses. Two Macs, and Macs that share one subnet, are
launched as before. The TCP ring still addresses each Mac by one IP, so it
needs a subnet every Mac can reach.

Rank zero is the Mac whose dashboard activates the deployment. It owns the
late pipeline layers and the private inference coordinator. For a 256 GiB Mac
paired with a 128 GiB Mac, rank zero should normally be the larger machine.

## Use the GUI

Start this source build on both Macs. In **Settings > Advanced**, enable
**Distributed Inference**, save, and restart oMLX. The **Cluster** tab, cluster
API routes, and Bonjour advertisement remain off until this explicit opt-in is
enabled.

### Automatic Peer Discovery


oMLX uses Bonjour/mDNS on the oMLX-specific `_omlx._tcp` service, plus an
IPv6 multicast fallback, to discover nearby Macs. The discovery is read-only
and never implies trust; a Mac is trusted only after code-based pairing.

### Setup Flow


On the coordinator:

1. Connect the Thunderbolt cable. A nearby Mac should appear under
   **Detected nearby** or via the QR code pairing.
2. Select the peer or enter its SSH hostname. **Check peer** records a new host
   alias automatically, refuses a changed key, and requires a non-interactive
   SSH login key.
3. Select **Downloaded model**, choose its local directory, set a reserve for
   KV/activations, and build the unequal plan.
4. Select JACCL, JACCL Ring, or the TCP Ring fallback and choose an execution
   profile. Leave **Auto benchmark & tune** enabled to calibrate both Macs and
   the selected link before the final shard plan is stored.
5. Review the final measured shard map, then activate.
6. Load or request that model through the normal oMLX API. If it was already
   loaded locally, unload it first so the new deployment applies.



Both dashboards show the complete rank-to-layer map while highlighting the
shard resident on that Mac. A 256 GiB Mac can therefore own more layers than a
128 GiB Mac; no 50/50 split is required. The planner uses the actual byte size
of each transformer layer and each Mac's usable capacity, so layer counts can
also differ when the model cannot be divided evenly.

TTFT, prefill tok/s, and decode tok/s are end-to-end pipeline measurements.
They describe the cooperating cluster, not independent per-rank speeds.
Layer range, planned weights, headroom, and KV ownership remain rank-specific.
Activation is lazy: it records an approved deployment and starts ranks when
oMLX next loads that model.

Deactivation prevents future distributed loads. An already-loaded engine
continues until the normal unload lifecycle so an admin click cannot interrupt
an in-flight request.

## Adding a discovered Mac to an existing cluster

1. On the coordinator, open **Cluster > Add Mac**. Choose **Add this Mac** on the discovered Mac’s row.
2. On that new Mac, open oMLX > Cluster. Select the coordinator and choose **Show code**. If discovery is unavailable, use **Add by IP** with the coordinator address shown in the membership panel.
3. The coordinator keeps the selected Mac’s pairing form open while waiting for its request. Once the request arrives, enter the six-digit code shown on the new Mac and approve it. A request from another Mac does not enable this form.
4. After pairing, the new Mac appears as a candidate. Preview the new model split, review it, and explicitly apply it. Pairing alone does not change or reload the active model.

Discovery is not authorization: the existing code-based pairing and placement approval remain required. Invalid or expired codes show an error in the selected form; retry or cancel there. Adding a member still uses the existing model staging, compatibility checks and protected deployment reload path.

## Forgetting an offline Mac or cluster

Each paired Mac in the active cluster list has a **Forget this Mac** action. It removes that Mac’s local pairing without contacting it. Model placements containing that Mac are removed after verified local teardown because a signed layer/rank assignment cannot remain valid after losing a member. Other Macs remain paired; create a new model placement with the remaining Macs.

The local Mac has a **Leave cluster** action. **Forget entire cluster** performs the same local departure: remove all saved placements and all local peer pairings. Neither action changes configuration on unreachable Macs. Each action requires its own confirmation.

Active requests and failed local process teardown block removal. Remote shutdown is explicitly unverified. SSH trust removal reuses the existing local pairing revocation path. Normal **Remove cluster setup** retains verified cluster-wide shutdown and does not remove pairings.

## Pending pairing cleanup

Cancelling a join clears the local attempt immediately. If the coordinator has not acknowledged withdrawal, the dashboard keeps a cleanup warning and retries while the tab is visible. The saved cancellation proof survives restart; a new attempt to the same coordinator waits for cleanup, while other coordinators remain usable.

The current coordinator returns success when a pending request is already absent. For the older response reported in #3623, HTTP 404 is accepted only when its JSON body explicitly says `{"detail": "no pending join request"}`. This clears the saved withdrawal and permits a fresh attempt to that coordinator.

A generic 404, missing endpoint, invalid/oversized response, connection failure or server error does not prove cleanup. Those cases retain the warning and cancellation proof. This change does not make an unreachable coordinator acknowledge withdrawal and does not remove existing paired devices or model deployments.

To abandon an old cleanup locally, select **Forget this cleanup**, then **Confirm forget** in the warning. This permanently removes saved withdrawal records on this Mac, including after restart, without contacting the other Mac. The other Mac may retain the old request. Current pairing, an active join and model deployments stay unchanged. A later cancellation can create a new warning. If saving fails, the warning and cancellation proof remain.

## Performance system

The activation benchmark runs a small, bounded MLX matrix workload on every
rank and measures a small-message collective plus a 1 MiB collective over the
selected backend. Compute results are stored as relative calibration signals,
not advertised model throughput. The planner combines decode and prefill
signals according to the selected profile, estimates each contiguous stage's
compute and activation-send time, and minimizes the slowest stage without ever
crossing a node's memory budget.

The benchmark is fail-soft. Missing ranks, non-finite values, timeouts, or
launcher failures discard all measurements and retain the already-verified
memory-only plan. A partial or stale measurement can never produce a
performance plan. The final plan hash includes the selected workload,
microbatch target, measurements, and exact layer ranges, and every worker
validates it before loading.

The three profiles provide conservative starting points:

| Profile | Decode concurrency | Prompt concurrency | Prefill step | Coalesced target | Ring connections/IP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interactive | 4 | 2 | 1,024 | 2 | 1 |
| Balanced | 8 | 4 | 2,048 | 4 | 2 |
| Throughput | 16 | 8 | 4,096 | 8 | 4 |

Auto-tuning reduces these values when the smallest stage has limited
headroom and bounds the MLX-LM prompt-cache budget. The coalesced target caps
MLX-LM's continuous prefill and completion batches; it is not a claim of a
new 1F1B pipeline scheduler. A rotating-KV token limit is optional and remains
blank by default so full context is preserved.

MLX-LM's pinned generation path already dispatches the next token with
`mx.async_eval`; oMLX capability-checks and reports that path in the live view.
Prompt-cache affinity keeps requests for the deployed model on the same
persistent rank set, allowing each rank's local cache to be reused.
Multi-connection tuning applies only to the TCP Ring backend. JACCL owns its
Thunderbolt RDMA connection strategy and never receives Ring-only flags.

**Experimental token-only output** is opt-in. For a model whose pipeline
forward path matches the pinned, validated contract, oMLX removes the final
hidden-state all-gather, samples on rank zero, and all-sums only the selected
token IDs so every rank advances the same local KV state. If source inspection
does not prove that exact contract, normal all-gather remains active. Seeded
single-request generation is rejected while this experimental mode is selected
because MLX-LM routes seeded requests outside its continuous-batch path.

These controls improve scheduling and remove avoidable communication, but the
decode latency of a pipeline still includes every stage and inter-stage send.
The live view therefore shows both predicted stage time and observed
end-to-end measurements so a poor cut, cache miss, or slow link is visible.

## Diagnostics

```bash
omlx cluster status --json
omlx cluster status --route-to 169.254.42.2
omlx cluster worker-smoke
omlx cluster collective-smoke
omlx cluster pipeline-smoke
```

`collective-smoke` is a two-rank loopback all-sum. `pipeline-smoke` executes a
small, real, unequal two-rank hybrid Nemotron-H graph and verifies both ranks
produce the same result. Neither proves the physical Thunderbolt path.

Plan a model before activating it:

```bash
omlx cluster plan \
  --model /absolute/path/to/model \
  --node studio=256GiB \
  --node mobile=128GiB \
  --reserve 8GiB \
  --json
```

Only safetensors headers are read. Fixed weights such as embeddings and the
language-model head are conservatively accounted on every rank. The plan
contains a SHA-256 digest checked by every worker before loading.

## Admin API

All cluster endpoints use the existing oMLX admin authentication:

```text
GET    /admin/api/cluster/runtime
POST   /admin/api/cluster/peer-probe
POST   /admin/api/cluster/autoconfigure
POST   /admin/api/cluster/stage
GET    /admin/api/cluster/stage/{job_id}
GET    /admin/api/cluster/deployments
POST   /admin/api/cluster/deployments
DELETE /admin/api/cluster/deployments/{deployment_id}
POST   /admin/api/cluster/replan
DELETE /admin/api/cluster/forget
```

Deployment records contain hostnames, communication IPs, RDMA device names,
assignments, and the plan hash. They never contain passwords, private keys, or
SSH options. The registry is written atomically with mode `0600`.

### NemoChonk Nano sessions

On a paired two-Mac deployment of the 40-layer Nano oQ4e text model, open
**Cluster → NemoChonk Nano** on the coordinator. The session controls start
off. On memory-constrained Macs choose **Unload weights** and confirm
before changing settings. This keeps the pairing and saved deployment.

![Initial deployment before enabling session options](../images/nano-session-off.png)

1. Choose the switches below, then **Preview changes**. Check the proposed
   layer split. The first number counts input layers on the peer. The
   second counts output layers on the coordinator.
2. Choose **Apply signed re-plan**. Both workers reload. Wait for **Ready**
   and check the current layer split. To restore ordinary distributed
   generation, disable prefix reuse and repeat with all switches off.

![Active 21/19 deployment with a public prefix](../images/nano-public-prefix.png)

| Setting | Admin request field | Client behavior |
| --- | --- | --- |
| Stream generated text | `nano_streaming` | Send `"stream": true` to receive committed output as it is generated. When disabled, the session buffers the answer. |
| Bounded priority | `nano_priority` | Set `"nano_priority": "interactive"` on an inference request to pass waiting work. Ordinary requests can be passed twice at most. Omit this field for default service. |
| Fixed two-token prediction | `nano_prediction` | The output worker drafts up to two tokens and checks them against the model. This requires the bundled prediction head and can move one layer to the peer. |
| 4-bit prediction table | `nano_draft_4bit` | Requires fixed prediction on the supported oQ4e 21/19 pair. Only the output rank’s copy of the draft input embedding changes. The target still verifies every token. |
| Keep input weights in memory | `nano_input_residency` | On a 21/19 split, ask Metal to keep more of the input worker’s weights resident. This can leave less memory for other apps. |
| Update only the prediction cache | `nano_cache_only` | For a confirmed token, save the keys, values and index entries the draft head needs next. Skip the rest of that draft computation. |
| Reuse the first draft step | `nano_reuse_first` | Keep the first draft cache entry computed from confirmed history. Rebuild later entries from verified tokens. |

#### Tune fixed two-token prediction

Enable **Fixed two-token prediction** to see the advanced controls. Each
starts off. To compare the two shortcuts, hold the split and residency
setting fixed. Run the same prompt with neither shortcut, each alone and
both together. The main model verifies every proposal in all four cases.
With both enabled, a reused entry needs no cache update. The cache-only
path handles the remaining confirmed rows. These changes apply within
one request and work with shared prefix reuse turned off.

![Signed 21/19 dashboard plan with residency and both prediction shortcuts enabled](../images/nano-prediction-options.png)

Residency sets a limit for the input worker process only. It leaves
existing system and worker overrides alone. At load time the worker
checks that at least 2 GB would remain available. The limit cannot exceed
29,466,382,168 bytes, the admitted weights, the worker budget or Metal’s
recommended working set. An unavailable limit or insufficient headroom
leaves the default in place. A checked box records the request. Check
`nano_input_wired_limit_bytes` on the input worker to see the limit applied
(zero means skipped). The value does not measure physical residency.
To revert, turn off the option and apply a new plan to reload both workers.

The switches are booleans. To automate the UI flow, send the deployment ID,
its execution profile and desired settings to `POST /admin/api/cluster/replan`.
Inspect the assignments, then repeat the same request with
`approved_placement` set to the returned `plan.placement_signature`.
Use the admin credentials only for cluster management.

#### Reuse one public opening

Choose **Set up public prefix** and enter the beginning of a public
document. All clients of the deployment can reuse it. Never put private
code, credentials or personal data here. Match the role and reasoning
effort used by the client. The coordinator needs a local copy of the
registered tokenizer. **Use public prefix** prepares the change. Check
the aligned token count, then preview and apply the signed plan.

Send the document again with each question. The first matching request
can fill one RAM checkpoint per worker. Both workers must hold the same
opening for a hit. A changed opening, a concurrent batch, a reload,
expiry or memory pressure can discard it. The suffix stays request-local.
The generic SSD prompt cache is independent of this feature.

For automation, `POST /admin/api/cluster/nano/prefix` takes a local
`model_path`, public `text`, `role` (user or system), `reasoning_effort`
(low, medium or high) and `max_tokens` (128–65,535). Include the two
returned fields and optional limits below in both replan requests.

| Admin field | Meaning |
| --- | --- |
| `nano_prefix_tokens` | Length rounded down to a multiple of 128, at most 65,408. Each matching prompt must continue beyond this point. |
| `nano_prefix_sha256` | Lowercase SHA-256 of consecutive unsigned big-endian 32-bit template token IDs. Custom tool templates can supply their own digest and count. |
| `nano_cache_mib` | Per-worker cap, 1–768 MiB. The default is 384 MiB. Use 512 MiB for an opening near 64K with prediction. |
| `nano_cache_ttl_s` | Retention after use, 1–3,600 seconds. Default 300. |
| `nano_reserve_mib` | Minimum available memory, 2,048–8,192 MiB. Default 2,048. |

Set the count to zero and the digest to an empty string to disable reuse.
The saved count is a policy. Check worker `cached_tokens` to confirm an
actual hit. This shortens prefill only.

#### Coding clients

For an OpenAI-compatible coding client, use the coordinator's ordinary
`/v1` base URL and inference credentials. Select the exact model ID
returned by `GET /v1/models`. Example chat request with all switches on:

```json
{
  "model": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
  "messages": [{"role": "user", "content": "Write a Python ceiling division function."}],
  "stream": true,
  "temperature": 0,
  "nano_priority": "interactive",
  "max_tokens": 512
}
```

Any switch enables a greedy text session. Omit temperature or set it to
zero. Keep penalties neutral and omit thinking budgets. Only an explicitly
approved public prefix can be shared. Resend the conversation and tool results on each
turn. The client handles tool execution. A formatted prompt and its reply
together must fit the smaller of the deployment limit and 65,664 tokens.
At 65,536 input tokens this leaves at most 128 for reasoning and output.

Prediction serves one request at a time. With prediction off, two waiting
requests can share the pipeline. Priority takes effect between batches.
It cannot interrupt a running prompt, and a disconnected stream can still
occupy the workers until its batch finishes.

## Current compatibility

- Pipeline-compatible text models use the upstream MLX-LM pipeline loader.
  Every worker verifies after loading that its exact approved unequal range is
  resident and fails closed if a model-specific pipeline hook ignored the
  plan.
- Nemotron-H receives a worker-local compatibility hook for its hybrid
  Mamba/attention cache layout and is covered by the real two-rank pipeline
  smoke test.
- DFlash, SpecPrefill, VLM MTP, TurboQuant KV, thinking budgets, guided
  grammar, and `logit_bias` are rejected for a distributed deployment rather
  than ignored.
- The first GUI activation flow intentionally supports two Macs. The schema,
  planner, launcher, and runtime support up to 64 ranks; a multi-peer GUI is
  follow-up work.
- Performance calibration is synthetic and intended for relative partitioning.
  Validate final throughput with the real model and workload.
- Cross-host JACCL/TB5 execution must still be validated on physical hardware.
  The repository tests do not claim that a loopback run proves RDMA.

## Verification

Run the cluster suite with the same Python environment used by oMLX:

```bash
python -m pytest \
  tests/test_cluster_*.py \
  tests/test_distributed_engine.py \
  -q

ruff check \
  omlx/cluster \
  omlx/engine/distributed.py \
  tests/test_cluster_*.py \
  tests/test_distributed_engine.py
```

Before describing JACCL as hardware-validated, record all of the following on
the two target Macs:

1. exact oMLX, MLX, MLX-LM, Python, and macOS versions;
2. Thunderbolt port/speed and `rdma_ctl`/`ibv_devices` output on both nodes;
3. route-to-peer interface on both nodes;
4. JACCL collective smoke over the direct link;
5. small pipeline model load, streamed generation, disconnect cancellation,
   forced rank failure, teardown, and restart;
6. performance-probe repeatability, measured shard cut, collective bandwidth,
   and comparison against the memory-only cut;
7. the target large model's per-rank resident memory, TTFT, prefill throughput,
   single-stream decode, concurrent aggregate decode, cache hit rate, pipeline
   utilization, and long-context KV growth.

### Different SSH usernames in the Cluster wizard

Pairing installs each Mac's key in the account that runs oMLX, and each Mac sends that account name with its pairing request or approval. The other Mac stores it and uses it for peer checks, model discovery and new plans, so Macs with different usernames need no extra setup.

A peer on an older oMLX version does not send its account name, and devices paired before this version have none stored. If the SSH check fails for such a device, enter the remote account's short login name in the **SSH username** field shown under the failed check and select **Save SSH username**, then re-run the checks. Clearing the field and saving removes the stored account, including one received during pairing, and falls back to your OpenSSH configuration. Existing signed deployments keep their original SSH targets; recreate their plan to use a changed username.
