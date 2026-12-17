# SPDX-License-Identifier: Apache-2.0
"""Convert Mistral Large 5 (NemoChonk) consolidated checkpoints to MLX format.

Usage:
    python -m omlx.patches.mistral_large5.convert --src SRC_DIR --dst DST_DIR
"""

import argparse
import base64
import json
import re
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    pre_tokenizers,
    processors,
)
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Split

from ..deepseek_v41.sharding import ShardWriter
from .config import ModelConfig, blocks_of_sublayers

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
_CONNECTION_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)

_VISION_LAYER_MAP = {
    "attention.wq.weight": "attention.q_proj.weight",
    "attention.wk.weight": "attention.k_proj.weight",
    "attention.wv.weight": "attention.v_proj.weight",
    "attention.wo.weight": "attention.o_proj.weight",
    "attention_norm.weight": "attention_norm.weight",
    "feed_forward.w1.weight": "feed_forward.gate_proj.weight",
    "feed_forward.w2.weight": "feed_forward.down_proj.weight",
    "feed_forward.w3.weight": "feed_forward.up_proj.weight",
    "ffn_norm.weight": "ffn_norm.weight",
}

_CHAT_TEMPLATE = """\
{{- bos_token -}}
{%- if reasoning_effort is defined and reasoning_effort is not none -%}
    {%- set effort = reasoning_effort -%}
{%- elif enable_thinking is defined and not enable_thinking -%}
    {%- set effort = 'none' -%}
{%- else -%}
    {%- set effort = 'high' -%}
{%- endif -%}
{%- set ns = namespace(first_user=true) -%}
{%- for message in messages -%}
    {%- if message['role'] == 'system' -%}
        {{- '[SYSTEM_PROMPT]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/SYSTEM_PROMPT]' -}}
    {%- elif message['role'] == 'user' -%}
        {%- if ns.first_user -%}
            {%- if tools is defined and tools -%}
                {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {%- if effort != 'none' -%}
                {{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
            {%- endif -%}
            {%- set ns.first_user = false -%}
        {%- endif -%}
        {{- '[INST]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'image' or chunk['type'] == 'image_url' -%}
                    {{- '[IMG]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif message['role'] == 'assistant' -%}
        {%- if message.get('reasoning_content') -%}
            {{- '[THINK]' + message['reasoning_content'] + '[/THINK]' -}}
        {%- endif -%}
        {%- if message.get('content') is string and message['content'] -%}
            {{- message['content'] -}}
        {%- elif message.get('content') is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'thinking' -%}
                    {{- '[THINK]' + chunk['thinking'] + '[/THINK]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- if message.get('tool_calls') -%}
            {%- for tool_call in message['tool_calls'] -%}
                {%- set fn = tool_call['function'] if 'function' in tool_call else tool_call -%}
                {%- set args = fn['arguments'] if fn['arguments'] is string else (fn['arguments'] | tojson) -%}
                {{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + args -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if not (loop.last and continue_final_message is defined and continue_final_message) -%}
            {{- eos_token -}}
        {%- endif -%}
    {%- elif message['role'] == 'tool' -%}
        {{- '[TOOL_RESULTS]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'image' or chunk['type'] == 'image_url' -%}
                    {{- '[IMG]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/TOOL_RESULTS]' -}}
    {%- endif -%}
{%- endfor -%}
"""


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def convert_tekken_to_hf(tekken_path: Path, dst: Path) -> None:
    """Convert Mistral Tekken v15 json to bit-exact HuggingFace tokenizer files."""
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    num_special = int(cfg["default_num_special_tokens"])
    vocab_size = int(cfg["default_vocab_size"])
    inner_vocab_size = vocab_size - num_special
    pattern = cfg["pattern"]

    bpe_ranks: dict[bytes, int] = {}
    for item in data["vocab"][:inner_vocab_size]:
        bpe_ranks[base64.b64decode(item["token_bytes"])] = int(item["rank"])

    byte_encoder = _bytes_to_unicode()

    def b2s(b: bytes) -> str:
        return "".join(byte_encoder[x] for x in b)

    vocab: dict[str, int] = {}
    special_tokens = list(data["special_tokens"])
    for idx in range(len(special_tokens), num_special):
        special_tokens.append(
            {"rank": idx, "token_str": f"<SPECIAL_{idx}>", "is_control": True}
        )
    for sp in special_tokens:
        vocab[sp["token_str"]] = int(sp["rank"])

    merges: list[tuple[bytes, bytes, int]] = []
    for tok_bytes, rank in bpe_ranks.items():
        vocab[b2s(tok_bytes)] = num_special + rank
        if len(tok_bytes) == 1:
            continue
        local = []
        for split_idx in range(1, len(tok_bytes)):
            left, right = tok_bytes[:split_idx], tok_bytes[split_idx:]
            if left in bpe_ranks and right in bpe_ranks:
                local.append((left, right, rank))
        local.sort(key=lambda item: (bpe_ranks[item[0]], bpe_ranks[item[1]]))
        merges.extend(local)
    merges.sort(key=lambda item: item[2])
    merges_str = [(b2s(left), b2s(right)) for left, right, _ in merges]

    tok = Tokenizer(BPE(vocab, merges_str, fuse_unk=False))
    tok.model.ignore_merges = True
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            Split(Regex(pattern), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.add_tokens(
        [
            AddedToken(
                sp["token_str"], normalized=False, special=bool(sp["is_control"])
            )
            for sp in special_tokens
        ]
    )
    tok.save(str(dst / "tokenizer.json"))

    added_tokens_decoder = {
        str(sp["rank"]): {
            "content": sp["token_str"],
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": bool(sp["is_control"]),
        }
        for sp in special_tokens
    }
    tokenizer_config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "added_tokens_decoder": added_tokens_decoder,
        "bos_token": "<s>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "model_max_length": 1048576,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": _CHAT_TEMPLATE,
    }
    (dst / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (dst / "chat_template.jinja").write_text(_CHAT_TEMPLATE, encoding="utf-8")
    special_tokens_map = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
    }
    (dst / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2) + "\n",
        encoding="utf-8",
    )


def write_processor_configs(config: ModelConfig, dst: Path) -> None:
    """Write Pixtral / Mistral3 processor configs for vision preprocessing."""
    if config.vision_config is None:
        return
    vc = config.vision_config
    preprocessor_config = {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "PixtralImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "patch_size": {"height": vc.patch_size, "width": vc.patch_size},
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
        "size": {"longest_edge": vc.image_size},
    }
    processor_config = {
        "image_break_token": "[IMG_BREAK]",
        "image_end_token": "[IMG_END]",
        "image_token": "[IMG]",
        "patch_size": vc.patch_size,
        "processor_class": "Mistral3Processor",
        "spatial_merge_size": config.spatial_merge_size,
    }
    (dst / "preprocessor_config.json").write_text(
        json.dumps(preprocessor_config, indent=2) + "\n", encoding="utf-8"
    )
    (dst / "processor_config.json").write_text(
        json.dumps(processor_config, indent=2) + "\n", encoding="utf-8"
    )


class _SafetensorsReader:
    """Random-access reader over consolidated safetensors shards."""

    def __init__(self, src: Path) -> None:
        self.src = src
        index_path = src / "consolidated.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = index["weight_map"]
            shard_names = sorted(set(self.weight_map.values()))
        else:
            shard_names = sorted(p.name for p in src.glob("consolidated*.safetensors"))
            self.weight_map = {}

        self._paths: dict[str, Path] = {}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        for name in shard_names:
            shard_path = src / name
            self._paths[name] = shard_path
            with open(shard_path, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            self._headers[name] = (8 + hlen, header)
            if not index_path.exists():
                for key in header:
                    if key != "__metadata__":
                        self.weight_map[key] = name

    def close(self) -> None:
        self._paths.clear()

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def read_raw(self, key: str) -> tuple[bytes, str, list[int]]:
        shard = self.weight_map[key]
        base, header = self._headers[shard]
        meta = header[key]
        start, end = meta["data_offsets"]
        with open(self._paths[shard], "rb") as fh:
            fh.seek(base + start)
            return fh.read(end - start), meta["dtype"], meta["shape"]

    def read_mlx(self, key: str) -> mx.array:
        raw, dtype, shape = self.read_raw(key)
        if dtype == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return mx.array(arr).view(mx.bfloat16)
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            return mx.array(arr, dtype=mx.float32)
        if dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
            return mx.array(arr, dtype=mx.float16)
        if dtype == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            return mx.array(arr, dtype=mx.uint8)
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key}")


def _map_subname(rest: str) -> str:
    conn = _CONNECTION_RE.match(rest)
    if conn is not None:
        branch, kind = conn.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        ("gate.", "router_biases", "routed_expert_", "shared_experts.")
    ):
        return f"mlp.{rest}"
    return rest


def _stack_experts(
    reader: _SafetensorsReader,
    expert_map: dict[int, str],
    num_experts: int,
    as_u32: bool,
) -> mx.array:
    """Stack per-expert uint8 weights or scales into one contiguous MLX array."""
    if len(expert_map) != num_experts:
        raise ValueError(
            f"Expected {num_experts} experts, found {len(expert_map)}"
        )
    raw0, dtype0, shape0 = reader.read_raw(expert_map[0])
    if dtype0 != "U8":
        raise ValueError(f"Expected U8 MXFP4 tensor, got {dtype0}")
    buf = np.empty((num_experts, *shape0), dtype=np.uint8)
    buf[0] = np.frombuffer(raw0, dtype=np.uint8).reshape(shape0)
    for eid in range(1, num_experts):
        raw, _, shape = reader.read_raw(expert_map[eid])
        buf[eid] = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    if as_u32:
        if shape0[-1] % 4 != 0:
            raise ValueError(f"MXFP4 row width {shape0[-1]} not divisible by 4")
        u32_view = buf.view("<u4").reshape(num_experts, shape0[0], shape0[1] // 4)
        return mx.array(u32_view)
    return mx.array(buf)


_TRUNK_QUANT_SUFFIXES = (
    "embed_tokens.weight",
    "lm_head.weight",
    "eagle_linear.weight",
    ".self_attn.wqkv_gate.weight",
    ".self_attn.qkv_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.w1.weight",
    ".mlp.w2.weight",
    ".mlp.shared_experts.w1.weight",
    ".mlp.shared_experts.w2.weight",
    ".mlp.routed_expert_down_proj.weight",
    ".mlp.routed_expert_up_proj.weight",
)
_TRUNK_AFFINE_GROUP = 64


def _emit_tensor(
    out: dict[str, mx.array],
    dst_key: str,
    arr: mx.array,
    trunk_bits: int,
) -> None:
    """Store a weight tensor, optionally quantizing large trunk projections to affine 8-bit."""
    if (
        trunk_bits == 8
        and arr.ndim == 2
        and arr.shape[-1] % _TRUNK_AFFINE_GROUP == 0
        and dst_key.endswith(_TRUNK_QUANT_SUFFIXES)
    ):
        stem = dst_key.removesuffix(".weight")
        w, s, b = mx.quantize(
            arr, group_size=_TRUNK_AFFINE_GROUP, bits=8, mode="affine"
        )
        out[f"{stem}.weight"] = w
        out[f"{stem}.scales"] = s
        out[f"{stem}.biases"] = b
        return
    out[dst_key] = arr


def convert_checkpoint(
    src: Path,
    dst: Path,
    include_mtp: bool = True,
    trunk_bits: int = 8,
) -> None:
    """Stream-convert a consolidated Mistral Large 5 checkpoint into MLX format."""
    if trunk_bits not in (8, 16):
        raise ValueError(f"Unsupported trunk_bits={trunk_bits}; expected 8 or 16")
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    params = json.loads((src / "params.json").read_text(encoding="utf-8"))
    config = ModelConfig.from_mistral_params(params)
    specs = config.text_config.layer_specs()
    sublayer_blocks = blocks_of_sublayers(config.text_config.hybrid_layer_pattern)
    num_experts = config.text_config.n_routed_experts

    print(
        f"Converting Mistral Large 5 ({len(specs)} blocks, {num_experts} experts, "
        f"trunk_bits={trunk_bits}) from {src} -> {dst}"
    )

    reader = _SafetensorsReader(src)
    writer = ShardWriter(dst)

    try:
        all_keys = set(reader.keys())
        consumed: set[str] = set()

        # Group keys by logical destination block so fused projections & stacked experts
        # are emitted cleanly with minimal peak RAM.
        block_keys: dict[int, dict[str, str]] = defaultdict(dict)
        block_experts: dict[tuple[int, str, str], dict[int, str]] = defaultdict(dict)
        mtp_keys: dict[int, dict[str, str]] = defaultdict(dict)
        mtp_experts: dict[tuple[int, str, str], dict[int, str]] = defaultdict(dict)
        vision_keys: dict[str, str] = {}
        top_keys: dict[str, str] = {}

        for key in sorted(all_keys):
            if key.endswith(".qscale_weight") or key.endswith(".qscale_act"):
                consumed.add(key)
                continue
            if ".image_tokens_fake_quantizer" in key:
                consumed.add(key)
                continue

            sub_m = _SUBLAYER_RE.match(key)
            if sub_m is not None:
                sub_idx = int(sub_m.group(1))
                rest = sub_m.group(2)
                blk_idx = sublayer_blocks[sub_idx]
                exp_m = _EXPERT_RE.match(rest)
                if exp_m is not None:
                    eid, proj, kind = int(exp_m.group(1)), exp_m.group(2), exp_m.group(3)
                    block_experts[(blk_idx, proj, kind)][eid] = key
                else:
                    block_keys[blk_idx][rest] = key
                continue

            mtp_m = _MTP_LAYER_RE.match(key)
            if mtp_m is not None:
                if not include_mtp:
                    consumed.add(key)
                    continue
                layer_idx = int(mtp_m.group(1))
                rest = mtp_m.group(2)
                exp_m = _EXPERT_RE.match(rest)
                if exp_m is not None:
                    eid, proj, kind = int(exp_m.group(1)), exp_m.group(2), exp_m.group(3)
                    mtp_experts[(layer_idx, proj, kind)][eid] = key
                else:
                    mtp_keys[layer_idx][rest] = key
                continue

            if key.startswith(
                (
                    "vision_encoder.",
                    "patch_merger.",
                    "pre_mm_projector_norm.",
                    "vision_language_adapter.",
                )
            ):
                vision_keys[key] = key
                continue

            top_keys[key] = key

        # 1. Top-level language model tensors
        top_out: dict[str, mx.array] = {}
        top_map = {
            "tok_embeddings.weight": "language_model.model.embed_tokens.weight",
            "norm.weight": "language_model.model.norm.weight",
            "wide_residual_readout.read_logit": "language_model.model.wide_residual_readout.read_logit",
            "output.weight": "language_model.lm_head.weight",
            "mtp_norm.weight": "language_model.mtp.norm.weight",
            "mtp_norm_e.weight": "language_model.mtp.norm_e.weight",
            "mtp_norm_h.weight": "language_model.mtp.norm_h.weight",
            "mtp_linear.weight": "language_model.mtp.eagle_linear.weight",
        }
        for src_key in list(top_keys):
            if src_key.startswith("mtp_") and not include_mtp:
                consumed.add(src_key)
                continue
            dst_key = top_map.get(src_key)
            if dst_key is None:
                raise ValueError(f"Unmapped top-level tensor: {src_key}")
            arr = reader.read_mlx(src_key)
            if dst_key.endswith("_logit"):
                arr = arr.astype(mx.float32)
            _emit_tensor(top_out, dst_key, arr, trunk_bits)
            consumed.add(src_key)
        writer.add(top_out)
        del top_out

        # 2. Vision encoder & projector
        if vision_keys:
            vis_out: dict[str, mx.array] = {}
            vis_n_heads = config.vision_config.num_attention_heads if config.vision_config else 16
            vis_head_dim = config.vision_config.head_dim if config.vision_config else 128
            for src_key in sorted(vision_keys):
                if src_key == "vision_encoder.patch_conv.weight":
                    arr = reader.read_mlx(src_key).transpose(0, 2, 3, 1)
                    vis_out["vision_tower.patch_conv.weight"] = arr
                elif src_key == "vision_encoder.ln_pre.weight":
                    vis_out["vision_tower.ln_pre.weight"] = reader.read_mlx(src_key)
                elif src_key == "pre_mm_projector_norm.weight":
                    vis_out["multi_modal_projector.norm.weight"] = reader.read_mlx(src_key)
                elif src_key == "patch_merger.merging_layer.weight":
                    vis_out["multi_modal_projector.patch_merger.merging_layer.weight"] = (
                        reader.read_mlx(src_key)
                    )
                elif src_key == "vision_language_adapter.w_in.weight":
                    vis_out["multi_modal_projector.linear_1.weight"] = reader.read_mlx(src_key)
                elif src_key == "vision_language_adapter.w_out.weight":
                    vis_out["multi_modal_projector.linear_2.weight"] = reader.read_mlx(src_key)
                elif src_key.startswith("vision_encoder.transformer.layers."):
                    prefix_rest = src_key.removeprefix("vision_encoder.transformer.layers.")
                    vlayer, _, vsub = prefix_rest.partition(".")
                    mapped_vsub = _VISION_LAYER_MAP.get(vsub)
                    if mapped_vsub is None:
                        raise ValueError(f"Unmapped vision tensor: {src_key}")
                    arr = reader.read_mlx(src_key)
                    # Permute Mistral interleaved 2D RoPE (q, k) -> HF rotate_half layout.
                    if vsub in ("attention.wq.weight", "attention.wk.weight"):
                        out_dim, in_dim = arr.shape
                        arr = (
                            arr.reshape(vis_n_heads, vis_head_dim // 2, 2, in_dim)
                            .transpose(0, 2, 1, 3)
                            .reshape(out_dim, in_dim)
                        )
                    vis_out[f"vision_tower.transformer.layers.{vlayer}.{mapped_vsub}"] = arr
                else:
                    raise ValueError(f"Unmapped vision tensor: {src_key}")
                consumed.add(src_key)
            writer.add(vis_out)
            del vis_out
            print(f"  Converted vision tower ({time.time() - t0:.1f}s)")

        # 3. Trunk decoder blocks (0..num_hidden_layers-1)
        for blk_idx, spec in enumerate(specs):
            prefix = f"language_model.model.layers.{blk_idx}"
            bmap = block_keys[blk_idx]
            out: dict[str, mx.array] = {}

            if spec.is_linear_attention:
                # Fuse wq, wk, wv, wo_gate -> wqkv_gate
                wqkv_parts = []
                for name in (
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo_gate.weight",
                ):
                    src_k = bmap.pop(name)
                    wqkv_parts.append(reader.read_mlx(src_k))
                    consumed.add(src_k)
                _emit_tensor(
                    out,
                    f"{prefix}.self_attn.wqkv_gate.weight",
                    mx.concatenate(wqkv_parts, axis=0),
                    trunk_bits,
                )

                # Fuse w_decay, w_beta -> w_decay_beta
                db_parts = []
                for name in ("attention.w_decay.weight", "attention.w_beta.weight"):
                    src_k = bmap.pop(name)
                    db_parts.append(reader.read_mlx(src_k))
                    consumed.add(src_k)
                out[f"{prefix}.self_attn.w_decay_beta.weight"] = mx.concatenate(
                    db_parts, axis=0
                )

                # Fuse q_conv1d, k_conv1d, v_conv1d -> conv1d (MLX Conv1d: [C, K, 1])
                conv_parts = []
                for name in (
                    "attention.q_conv1d.weight",
                    "attention.k_conv1d.weight",
                    "attention.v_conv1d.weight",
                ):
                    src_k = bmap.pop(name)
                    conv_parts.append(reader.read_mlx(src_k))
                    consumed.add(src_k)
                out[f"{prefix}.self_attn.conv1d.weight"] = mx.expand_dims(
                    mx.concatenate(conv_parts, axis=0), axis=-1
                )
            else:
                # Sparse MQA: fuse wq, wk, wv -> qkv_proj
                qkv_parts = []
                for name in (
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                ):
                    src_k = bmap.pop(name)
                    qkv_parts.append(reader.read_mlx(src_k))
                    consumed.add(src_k)
                _emit_tensor(
                    out,
                    f"{prefix}.self_attn.qkv_proj.weight",
                    mx.concatenate(qkv_parts, axis=0),
                    trunk_bits,
                )

            # Remaining non-expert block tensors
            for rest, src_k in sorted(bmap.items()):
                mapped = _map_subname(rest)
                arr = reader.read_mlx(src_k)
                if mapped.endswith(("_logit", "A_log", "dt_bias", "router_biases")):
                    arr = arr.astype(mx.float32)
                _emit_tensor(out, f"{prefix}.{mapped}", arr, trunk_bits)
                consumed.add(src_k)

            writer.add(out)
            del out

            # Stacked MXFP4 routed experts (one projection at a time to cap peak RAM)
            if spec.is_moe:
                for proj in ("w1", "w2"):
                    w_map = block_experts.pop((blk_idx, proj, "weight"))
                    s_map = block_experts.pop((blk_idx, proj, "weight_scale"))
                    w_arr = _stack_experts(reader, w_map, num_experts, as_u32=True)
                    s_arr = _stack_experts(reader, s_map, num_experts, as_u32=False)
                    consumed.update(w_map.values())
                    consumed.update(s_map.values())
                    writer.add(
                        {
                            f"{prefix}.mlp.switch_mlp.{proj}.weight": w_arr,
                            f"{prefix}.mlp.switch_mlp.{proj}.scales": s_arr,
                        }
                    )
                    del w_arr, s_arr

            if (blk_idx + 1) % 8 == 0 or blk_idx == len(specs) - 1:
                print(
                    f"  Converted block {blk_idx + 1}/{len(specs)} "
                    f"({spec.mixer_type}/{spec.ffn_type}, {time.time() - t0:.1f}s)"
                )

        # 4. MTP layers
        if include_mtp and mtp_keys:
            for layer_idx in sorted(mtp_keys):
                prefix = f"language_model.mtp.layers.{layer_idx}"
                mmap = mtp_keys[layer_idx]
                out = {}
                qkv_parts = []
                for name in (
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                ):
                    src_k = mmap.pop(name)
                    qkv_parts.append(reader.read_mlx(src_k))
                    consumed.add(src_k)
                _emit_tensor(
                    out,
                    f"{prefix}.self_attn.qkv_proj.weight",
                    mx.concatenate(qkv_parts, axis=0),
                    trunk_bits,
                )
                for rest, src_k in sorted(mmap.items()):
                    mapped = _map_subname(rest)
                    arr = reader.read_mlx(src_k)
                    if mapped.endswith(("router_biases",)):
                        arr = arr.astype(mx.float32)
                    _emit_tensor(out, f"{prefix}.{mapped}", arr, trunk_bits)
                    consumed.add(src_k)
                writer.add(out)
                del out

                for proj in ("w1", "w2"):
                    if (layer_idx, proj, "weight") in mtp_experts:
                        w_map = mtp_experts.pop((layer_idx, proj, "weight"))
                        s_map = mtp_experts.pop((layer_idx, proj, "weight_scale"))
                        w_arr = _stack_experts(reader, w_map, num_experts, as_u32=True)
                        s_arr = _stack_experts(reader, s_map, num_experts, as_u32=False)
                        consumed.update(w_map.values())
                        consumed.update(s_map.values())
                        writer.add(
                            {
                                f"{prefix}.mlp.switch_mlp.{proj}.weight": w_arr,
                                f"{prefix}.mlp.switch_mlp.{proj}.scales": s_arr,
                            }
                        )
                        del w_arr, s_arr
            print(f"  Converted MTP layers ({time.time() - t0:.1f}s)")

        missing = all_keys - consumed
        if missing:
            raise RuntimeError(
                f"Unconverted tensors ({len(missing)}): {sorted(missing)[:10]}"
            )

        weight_map = writer.finish()
        total_size = sum((dst / fname).stat().st_size for fname in set(weight_map.values()))
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    finally:
        reader.close()

    # 5. Config, tokenizer, and processor files
    (dst / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(src / "params.json", dst / "params.json")
    tekken_path = src / "tekken.json"
    if tekken_path.exists():
        print(f"  Converting tekken.json -> tokenizer.json ({time.time() - t0:.1f}s)")
        convert_tekken_to_hf(tekken_path, dst)
        shutil.copy2(tekken_path, dst / "tekken.json")
    write_processor_configs(config, dst)

    print(
        f"Done! Wrote {len(set(weight_map.values()))} shards "
        f"({total_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Mistral Large 5 (NemoChonk) consolidated checkpoint to MLX."
    )
    parser.add_argument("--src", type=Path, required=True, help="Source Mistral checkpoint dir")
    parser.add_argument("--dst", type=Path, required=True, help="Destination MLX model dir")
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="Omit MTP draft head weights from converted checkpoint",
    )
    parser.add_argument(
        "--trunk-bits",
        type=int,
        choices=(8, 16),
        default=8,
        help="Bit width for large trunk/MTP projections (8=affine8 group64, 16=bf16)",
    )
    args = parser.parse_args()
    convert_checkpoint(
        args.src,
        args.dst,
        include_mtp=not args.no_mtp,
        trunk_bits=args.trunk_bits,
    )


if __name__ == "__main__":
    main()
