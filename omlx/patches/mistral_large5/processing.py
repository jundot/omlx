# SPDX-License-Identifier: Apache-2.0
"""Tokenizer and Pixtral multimodal processor loading for Mistral Large 5."""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from mlx_vlm.models.base import load_chat_template
from mlx_vlm.models.mistral3.processing_mistral3 import Mistral3Processor
from mlx_vlm.models.pixtral.image_processing_pixtral import PixtralImageProcessor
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
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .config import ModelConfig

# transformers: continue_final_message reaches Jinja only as this tag in the content.
CHAT_TEMPLATE = """\
{{- bos_token -}}
{%- if reasoning_effort is defined and reasoning_effort is not none -%}
    {%- set effort = reasoning_effort -%}
{%- elif enable_thinking is defined and not enable_thinking -%}
    {%- set effort = 'low' -%}
{%- else -%}
    {%- set effort = 'high' -%}
{%- endif -%}
{%- if effort in ['none', 'minimal'] -%}
    {%- set effort = 'low' -%}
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
            {{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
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
        {%- set keep_thinking = preserve_thinking is not false or (loop.last and 'CONTINUE_FINAL_MESSAGE_TAG' in (message.get('content') | string)) -%}
        {%- if keep_thinking and message.get('reasoning_content') -%}
            {{- '[THINK]' + message['reasoning_content'] + '[/THINK]' -}}
        {%- endif -%}
        {%- if message.get('content') is string and message['content'] -%}
            {{- message['content'] -}}
        {%- elif message.get('content') is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if keep_thinking and chunk['type'] == 'thinking' -%}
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

_FIRST_TEMPLATE_SHA256 = (
    "e7f66419f8075f348f368375c02e04c63b2e740fd8e58540e9c9a17459e207d5"
)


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


def tekken_tokenizer(tekken_path: Path) -> Tokenizer:
    """Build a bit-exact HuggingFace fast tokenizer from a Mistral Tekken v15 json."""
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
    return tok


def write_tokenizer_files(
    tokenizer: Tokenizer, dst: Path, config: dict[str, Any]
) -> None:
    """Write the HF tokenizer files and the chat template next to a model."""
    tokenizer.save(str(dst / "tokenizer.json"))
    added_tokens_decoder = {
        str(token_id): {
            "content": token.content,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": token.special,
        }
        for token_id, token in sorted(tokenizer.get_added_tokens_decoder().items())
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
        "model_max_length": config["text_config"]["max_position_embeddings"],
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": CHAT_TEMPLATE,
    }
    (dst / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (dst / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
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


def load_tokenizer(path: Path, *, trust_remote_code: bool = False) -> Any:
    """Load the converted HuggingFace fast tokenizer without MistralCommonBackend."""
    tok_json = path / "tokenizer.json"
    if tok_json.exists():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            fix_mistral_regex=True,
            trust_remote_code=trust_remote_code,
        )
    load_chat_template(tokenizer, str(path))
    template = str(tokenizer.chat_template).encode()
    if hashlib.sha256(template).hexdigest() == _FIRST_TEMPLATE_SHA256:
        tokenizer.chat_template = CHAT_TEMPLATE
    vocab = tokenizer.get_added_vocab()
    if "[THINK]" in vocab and "[/THINK]" in vocab:
        tokenizer.think_start_id = vocab["[THINK]"]
        tokenizer.think_end_id = vocab["[/THINK]"]
    return tokenizer


def load_processor(path: Path, *, trust_remote_code: bool = False) -> Any:
    """Load a Mistral3Processor backed by the HF fast tokenizer and Pixtral image processor."""
    tokenizer = load_tokenizer(path, trust_remote_code=trust_remote_code)
    proc_cfg_path = path / "processor_config.json"
    proc_cfg = (
        json.loads(proc_cfg_path.read_text(encoding="utf-8"))
        if proc_cfg_path.exists()
        else {}
    )
    preproc_path = path / "preprocessor_config.json"
    if preproc_path.exists():
        image_processor = PixtralImageProcessor.from_pretrained(str(path))
    else:
        image_processor = PixtralImageProcessor()

    processor = Mistral3Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        patch_size=int(proc_cfg.get("patch_size", 14)),
        spatial_merge_size=int(proc_cfg.get("spatial_merge_size", 2)),
        image_token=str(proc_cfg.get("image_token", "[IMG]")),
        image_break_token=str(proc_cfg.get("image_break_token", "[IMG_BREAK]")),
        image_end_token=str(proc_cfg.get("image_end_token", "[IMG_END]")),
    )
    processor.chat_template = tokenizer.chat_template
    return processor
