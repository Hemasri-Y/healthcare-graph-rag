"""Sub-word tokenization for strict context budgeting (spec step 3).

Uses the BGE WordPiece tokenizer when cached locally, else tiktoken, else a
regex approximation. All three expose the same interface.
"""
from __future__ import annotations

import re
from functools import lru_cache

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class RegexTokenizer:
    name = "regex"

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in _WORD.finditer(text)]

    def count(self, text: str) -> int:
        return len(self.spans(text))


class HFTokenizer:
    name = "bge-wordpiece"

    def __init__(self, tok):
        self.tok = tok

    def spans(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


@lru_cache(maxsize=1)
def get_tokenizer(prefer: str = "auto"):
    if prefer in ("auto", "bge"):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5", local_files_only=True)
            tok.model_max_length = 10**9
            return HFTokenizer(tok)
        except Exception:
            if prefer == "bge":
                raise
    return RegexTokenizer()


def count_tokens(text: str) -> int:
    return get_tokenizer().count(text)
