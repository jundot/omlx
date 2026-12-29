# SPDX-License-Identifier: Apache-2.0
"""Turn an operator-selected public prompt into a bounded token commitment."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr


class NanoPrefixRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: StrictStr = Field(min_length=1, max_length=4096)
    role: Literal["user", "system"]
    reasoning_effort: Literal["low", "medium", "high"]
    text: StrictStr = Field(min_length=1, max_length=524288)
    max_tokens: StrictInt = Field(ge=128, le=65535)


def public_prefix(path: Path, request: NanoPrefixRequest) -> dict[str, int | str]:
    from mlx_lm.tokenizer_utils import load

    tok = load(path, {"trust_remote_code": False, "local_files_only": True})

    def encode(suffix: str) -> list[int]:
        messages = [{"role": request.role, "content": request.text}]
        if request.role == "system":
            messages.append({"role": "user", "content": suffix})
        else:
            messages[0]["content"] += suffix
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=request.reasoning_effort,
        )
        return tok.encode(rendered, add_special_tokens=False)

    # Two continuations exclude the variable end of the chat template and
    # any boundary token whose bytes would depend on the next question.
    left, right = encode(" A"), encode("\n9")
    limit = min(len(left), len(right), request.max_tokens)
    end = next((i for i in range(limit) if left[i] != right[i]), limit)
    count = end - end % 128
    if not count:
        raise ValueError("The public prompt must fill at least one 128-token block")
    packed = struct.pack(f">{count}I", *left[:count])
    return {
        "nano_prefix_tokens": count,
        "nano_prefix_sha256": hashlib.sha256(packed).hexdigest(),
    }
