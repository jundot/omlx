# Affine8 KV cache

Affine8 is an optional signed 8-bit cache format for standard full-attention
layers. It uses roughly twice Affine4's KV storage in exchange for lower
quantization error. Affine8 decode uses a packed Metal TensorOps attention kernel,
with a portable MLX attention path on systems without TensorOps and for unsupported
shapes. No custom extension build or environment variable is required.

Enable **KV cache compression** under **Model settings → Memory Saving**, then
select **Affine8 (8-bit)** under **Format**. The
setting takes effect after engine reload:

```json
{
  "turboquant_kv_enabled": true,
  "turboquant_kv_scheme": "affine8",
  "turboquant_kv_bits": 8
}
```

Existing setting names are retained for configuration compatibility. Affine8,
[Affine4](affine4.md), and TurboQuant are distinct formats; changing format
reloads the engine and invalidates incompatible cached prefixes.

## Coverage and lifecycle

Cache conversion depends on attention and cache interfaces, without a model-name
allowlist or fixed query/KV head counts. Standard MHA, MQA, and GQA layers use
Affine8. Recurrent and sliding-window layers in hybrid models retain native
caches. MLA and composite caches that expose tensors directly remain ineligible,
matching existing quantized-cache restrictions.

TensorOps attention covers decode and verification queries of up to 24 rows,
head dimensions divisible by 32 through 512, and attention sinks. Grouped query
rows that do not fit one launch run as several launches. Other dimensions and
longer queries use portable MLX attention. Boolean and additive masks retain
their meaning.

New full-attention KV is compressed during each layer's prefill update. Portable
attention evaluates and copies each layer output into a graph leaf before
returning, bounding unpacked KV lifetime across layers. Long portable queries
also run in bounded query blocks. The last full-attention layer remains native by
default under `turboquant_skip_last`.

Snapshots record format, seed, and original K/V dimensions. Prefix and SSD
restores preserve packed state without requantization. Restored prefixes, normal
prefill, SpecPrefill sparse continuation, and decode all retain selected format.
Malformed metadata or incompatible block chains cause a cache miss.

Keys and values use independent deterministic orthogonal rotations. Signed 8-bit
codes are packed into `uint32` words with one float32 scale per token/head vector.
For head dimension 256, one Affine8 K or V vector occupies 260 bytes, compared
with 132 bytes for Affine4 and 512 bytes in float16. Retained native layers reduce
whole-model compression. Affine8 is lossy: generated text can differ from native
KV, TurboQuant, or Affine4, and prefill chunk size can affect output.

## Mistral Large 5

Mistral Large 5 keeps each sparse-attention layer's cache as a composite of K/V
and indexer keys, so the conversion above does not apply to it. With Affine8
selected, its attention layers pack K/V themselves. Each cached key or value
vector becomes one `uint8` row: 8-bit codes, then a float16 scale and offset for
every 64 values. A 256-wide vector takes 272 bytes instead of 512. Indexer keys
stay in the model dtype, so a token of context costs 9,600 bytes on the Flash
layout instead of 15,360.

Rows are packed as they are written and unpacked where they are read: the top-k
rows a decode or verify step selects, or one layer's whole cache while a prompt
chunk runs. The rows live in the layer's existing `KVCache`, so reserved
capacity, block storage, restore and draft rollback are unchanged. The draft
head's own cache is not packed. The last sparse-attention layer is packed too:
`turboquant_skip_last` has no effect here. TurboQuant and Affine4 are not available
for this model; selecting them leaves the native layout in place.

Cache blocks written in one layout are not read in the other. Turning the
setting on or off reloads the engine and the first request of each conversation
recomputes its prefix.

## Format comparison

Apple M5 Pro, 48 GiB; Qwen3.8-27B-oQ4e-mtp; 8,192 prompt tokens; 128
generated tokens; 2,048-token cold-prefill chunks; greedy decode with termination
tokens suppressed; speculation and ANE disabled. Identical model weights and
prompts were used. Each format ran twice in forward/reverse order; throughput is
arithmetic mean and memory is maximum active MLX allocation.

| KV format | Prefill tok/s | Decode tok/s | Peak active MLX GiB | K/V storage at head dim 256 |
|---|---:|---:|---:|---:|
| Native BF16 | 467.0 | 16.0 | 18.692 | 512 B/vector |
| TurboQuant4 | 465.8 | 15.5 | 18.692 | format-dependent packed codebook |
| Affine4 | 456.1 | 16.1 | 18.345 | 132 B/vector |
| Affine8 | 459.8 | 15.9 | 18.462 | 260 B/vector |

Peak memory includes model weights and prefill transients, not only KV storage.
These focused local measurements show representative tradeoffs, not confidence
intervals or universal speedups.

Qwen3.8-27B-oQ4e-mtp with a 32,767-token prompt, 2,048-token chunks and 128 greedy tokens, every full-attention layer compressed, one run per format starting below 45 °C. Throughput is tok/s. Peak is MLX active memory above the weights during prefill.

| KV format | M3 Ultra prefill | M3 Ultra decode | M5 Max prefill | M5 Max decode | Prefill peak | Full-attention KV |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 | 407.2 | 28.7 | 729.8 | 26.1 | 4.66 GiB | 2.00 GiB |
| Affine4 | 397.9 | 25.7 | 699.0 | 25.5 | 3.19 GiB | 0.52 GiB |
| Affine8 | 398.1 | 26.1 | 696.7 | 25.6 | 3.68 GiB | 1.02 GiB |

## Long-context quality check

A paired 13,235-token passkey retrieval check used same Qwen3.8 weights, prompt,
greedy decoding, and cold incremental prefill for every format. Chunk sizes 512
and 2,048 were tested in forward and reverse format order. Native BF16,
TurboQuant4, Affine4, and Affine8 all returned `ZXQJ-4827` exactly: 8/8 successful
runs. This focused check exercises information near prompt start across long
filler; it does not establish general semantic quality or long-context accuracy.
