# Activation Steering: behaviour variants of one loaded model

Activation steering removes a few directions from what each layer writes into
the residual stream. With a refusal direction it turns off most refusals. The
weights stay as they are. The pack is chosen per request, so one loaded copy
can serve stock and steered requests at the same time, even in one batch.

For each steered layer, a writer output `y` (attention, MoE or Engram) becomes

```
y' = y - alpha * R^T (R y)
```

where the rows of `R` are the pack's orthonormal directions for that layer.
At `alpha = 1` this equals orthogonalizing the writer's weights against `R`
(classic abliteration), without touching the weights.

Supported models: DeepSeek-V4.1 on the single-machine text engine, including
DSpark speculative decoding. Cluster mode and other architectures refuse a
steered request with an error.

## Packs

A pack is a folder in `<settings folder>/steering/`, next to
`model_settings.json`. The folder name is the pack id.

- `pack.json`
  - `name`, `description`: shown in the dashboard;
  - `model_type`, `hidden_size`, `num_layers`: the model the pack was made for.
    A pack is refused for any other model;
  - `layers`: the layers to steer, as ids or `"a-b"` ranges;
  - `alpha`: a number, or per layer `{"default": 1.25, "12": 0.8}`;
  - `writers`: optional, any of `attn`, `ffn`, `engram`. Default: all three;
  - `mtp`: optional, how the DSpark draft stages are steered:
    - `last` (default): with the directions of the last steered layer;
    - `own`: with their own directions, rows `num_layers` and up;
    - `none`: not steered.
- `directions.safetensors`: one float32 tensor `directions` of shape
  `[layers, k, hidden_size]` with `k <= 4`.
  - The rows of each layer are orthonormal.
  - A layer without a direction has zero rows.

A pack is checked when it is selected, and again for each request. Files that
change on disk are reloaded on the next request.

## Using it

Per model, in **Model Settings → Experimental → Activation Steering**, pick a
pack. Packs that don't fit the model are listed but cannot be selected.
Changing the pack never reloads the engine.

Set on the model itself, the pack applies to every request to that model.
To keep the model as it is and serve a steered variant next to it, save the
settings as a profile and turn on **Expose as model**. For a profile named
`unlocked` on `deepseek`, the steered variant is `deepseek:unlocked` in
`/v1/models`, and `deepseek` stays stock.

With the settings API:

```json
{"steering_pack": "refusal-1214"}
```

## What stays exact

- Rows without a pack are copied unchanged. A stock request gives the same
  tokens alone, next to steered requests, and with the feature never used.
- The prefix cache key of a steered request is salted with the pack's hash
  from token 0. Steered and stock requests, or requests on two packs, never
  share cached blocks.
- Steered requests prefill on their own: they don't join packed prefills or
  use a prefill helper Mac.
