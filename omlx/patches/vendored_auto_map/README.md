# Vendored auto_map tokenizer/processor registry

Some model repositories declare `auto_map` in their `tokenizer_config.json`
or `preprocessor_config.json`, which makes transformers execute Python from
the repository. oMLX rejects custom code by default, so those models fail to
load. This package vendors reviewed copies of the tokenizer/processor modules
and registers them locally, so the auto classes resolve them without importing
anything from the model repository.

## How it works

- `vendor/<name>/` holds verbatim copies of the repository's `.py` files,
  each with its `LICENSE` alongside.
- `registry/<model_type>.json` describes one model type: the vendored modules
  with their sha256 hashes, the source repo and revision, and the tokenizer
  and processor classes to register.
- `apply_vendored_auto_map_patch()` registers each class under its
  `model_type`, so `AutoTokenizer`/`AutoProcessor` resolve it as local code.
  The dispatch in `omlx/utils/model_loading.py` applies the patch only for
  model types a registry file declares.
- Each vendored file is hash-checked against its registry entry **before it
  is imported**, so a drifted or tampered file never executes; it falls
  through to transformers' own gate instead. `trust_remote_code=False` still
  rejects every model without a vendored match.

## Scope

This registry covers `auto_map` tokenizer/processor code only. A `config.json`
that declares `auto_map` is still gated by oMLX's existing remote-code check:
with `trust_remote_code=False` the load is rejected before any repository code
runs, and there is no vendored config path in this package. Model architecture
modules vendored under `config.json`'s `model_file` (e.g.
`patches/raon1_mini`) and mlx-vlm compat trees (e.g.
`patches/mlx_vlm_qwen4_exp_compat`) solve different problems and stay in
their dedicated patches.

## Adding a model

1. Copy the repository's tokenizer/processor `.py` files, and its `LICENSE`,
   into `vendor/<name>/`.
2. Add `registry/<model_type>.json` with the model type, source repo and
   revision, the module entries with their sha256 hashes, and the
   `class_reference` for each tokenizer and processor class. See the worked
   example below.
3. Add a regression test that loads the tokenizer through `AutoTokenizer`
   with `trust_remote_code=False` and asserts the vendored class is used.

---

## Worked example: adding a model

Suppose a repository `org/Some-Model-Q4` declares `model_type: some_new_moe`
and its `tokenizer_config.json` maps `AutoTokenizer` to
`tokenization_some_new.SomeNewTokenizer`.

The tree ends up as:

```
omlx/patches/vendored_auto_map/
├── registry/
│   └── some_new_moe.json      ← the new registry file
└── vendor/
    └── some_new/              ← one directory per source repo
        ├── LICENSE            ← the repository's license
        ├── tokenization_some_new.py
        └── encoding_some_new.py
```

`registry/some_new_moe.json`:

```json
{
  "model_type": "some_new_moe",
  "source_repo": "org/Some-Model-Q4",
  "source_revision": "abc123def456...",
  "modules": {
    "tokenization_some_new.py": {
      "module": "omlx.patches.vendored_auto_map.vendor.some_new.tokenization_some_new",
      "sha256": "<sha256 of the vendored file>"
    },
    "encoding_some_new.py": {
      "module": "omlx.patches.vendored_auto_map.vendor.some_new.encoding_some_new",
      "sha256": "<sha256 of the vendored file>"
    }
  },
  "tokenizers": [
    {"class_reference": "tokenization_some_new.SomeNewTokenizer"}
  ],
  "processors": []
}
```

The `module` value is the dotted path of the vendored file; `sha256` is
computed from the file as copied (`sha256sum vendor/some_new/*.py`). The
`class_reference` values are exactly what the repository's `auto_map` names,
so transformers resolves them locally instead of reaching for the repository's
own code.