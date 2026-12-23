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

Supported models: DeepSeek-V4.1 on one Mac, including DSpark speculative
decoding and image input. A request that names a pack on a cluster or on
another architecture fails with status 400; it never runs unsteered.

## Packs

A pack is a folder in `<settings folder>/steering/`, next to
`model_settings.json`. The folder name is the pack id.

- `pack.json`
  - `name`, `description`: shown in the dashboard;
  - `model_type`, `hidden_size`, `num_layers`: the model the pack was made for.
    A pack is refused for any other model;
  - `model_fingerprint`: optional, the checkpoint the pack was made for. Another
    release with the same sizes is refused; quantizations of the same release
    share a fingerprint. `GET /admin/api/models/{model_id}/steering-packs`
    reports it as `fingerprint`;
  - `layers`: the layers to steer, as ids or `"a-b"` ranges;
  - `alpha`: a number from 0 to 2, or one per layer: `{"default": 1.25, "12": 0.8}`;
  - `writers`: optional, any of `attn`, `ffn`, `engram`. Default: all three;
  - `mtp`: optional, how the DSpark draft stages are steered:
    - `last` (default): with the directions and alpha of the last steered layer;
    - `own`: with their own directions, rows `num_layers` and up;
    - `none`: not steered.
- `directions.safetensors`: one float32 tensor `directions` of shape
  `[layers, k, hidden_size]` with `k <= 4`.
  - The rows of each layer are orthonormal.
  - A layer without a direction has zero rows.

A pack is checked when it is selected and again when one of its files changes.
A request on a broken pack fails with status 400.

## Using it

Per model, in **Model Settings → Experimental → Activation Steering**, pick a
pack. Packs that don't fit the model are listed but cannot be selected.
Changing the pack never reloads the engine.

Set on the model itself, the pack applies to every request to that model.
To keep the model as it is and serve a steered variant next to it, save the
settings as a profile and turn on **Expose as model**. For a profile named
`unlocked` on `deepseek`, the steered variant is `deepseek:unlocked` in
`/v1/models`, and `deepseek` stays stock. A profile saved with the pack **Off**
(`"steering_pack": null`) is stock even when the model has a pack. A profile
that doesn't have the field uses the pack set on the model.

With the settings API:

```json
{"steering_pack": "refusal-1214"}
```

## What stays exact

- Rows without a pack are copied unchanged. A stock request in a batch with
  steered requests gives the same tokens as in a batch of stock requests.
- The prefix cache key of a steered request is salted with the pack's hash
  from token 0. Steered and stock requests, or requests on two packs, never
  share cached blocks.
- Steered requests prefill on their own: they don't join packed prefills or
  use a prefill helper Mac.
