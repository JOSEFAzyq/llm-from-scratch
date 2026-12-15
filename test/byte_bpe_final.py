
"""Final implementation of our custom Byte-level BPE."""

import json
from pathlib import Path

from byte_bpe_v2 import PATTERN
from byte_bpe_v3 import ByteBPETokenizer as ByteBPEV3


SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
]


class ByteBPETokenizer(ByteBPEV3):

    def __init__(self):

        super().__init__()

        self.special_tokens: dict[str, int] = {}

    def __len__(self) -> int:

        return len(self.vocab)

    @property
    def eos_token_id(self) -> int:

        return self.special_tokens["<eos>"]

    @property
    def pad_token_id(self) -> int:

        return self.special_tokens["<pad>"]

    # ======================================
    # 1. Special Tokens
    # ======================================

    def _append_special_tokens(self):

        self.special_tokens = {}

        for token in SPECIAL_TOKENS:

            new_id = len(self.vocab)

            self.special_tokens[token] = new_id

            self.vocab[new_id] = token.encode("utf-8")

    # ======================================
    # 2. Train
    # ======================================

    def train(
        self,
        texts,
        vocab_size: int,
        min_frequency: int = 2,
        debug: bool = False
    ):

        normal_vocab_size = (
            vocab_size - len(SPECIAL_TOKENS)
        )

        if normal_vocab_size < 256:
            raise ValueError("Vocabulary size too small")

        super().train(
            texts=texts,
            vocab_size=normal_vocab_size,
            min_frequency=min_frequency,
            debug=debug
        )

        self._append_special_tokens()

        print("Special tokens:", self.special_tokens)
        print("Final vocabulary size:", len(self))

    # ======================================
    # 3. Encode
    # ======================================

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False
    ) -> list[int]:

        ids = super().encode(text)

        if add_bos:
            ids.insert(
                0, self.special_tokens["<bos>"]
            )

        if add_eos:
            ids.append(self.eos_token_id)

        return ids

    # ======================================
    # 4. Decode
    # ======================================

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        errors: str = "strict"
    ) -> str:

        special_ids = set(
            self.special_tokens.values()
        )

        raw_bytes = b"".join(
            self.vocab[idx]
            for idx in ids
            if not (
                skip_special_tokens
                and idx in special_ids
            )
        )

        return raw_bytes.decode(
            "utf-8",
            errors=errors
        )

    # ======================================
    # 5. Save
    # ======================================

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "version": 1,
            "type": "byte_bpe",
            "vocab_size": len(self),

            "pattern": PATTERN.pattern,
            "pattern_flags": int(PATTERN.flags),

            "merges": [
                [left, right, new_id]
                for (left, right), new_id
                in sorted(
                    self.merges.items(),
                    key=lambda item: item[1]
                )
            ],

            "special_tokens": self.special_tokens
        }

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

    # ======================================
    # 6. Load
    # ======================================

    @classmethod
    def load(cls, path):

        with open(
            path,
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if data["version"] != 1:
            raise ValueError("Unsupported version")

        if data["type"] != "byte_bpe":
            raise ValueError("Unsupported tokenizer")

        if (
            data["pattern"] != PATTERN.pattern
            or data["pattern_flags"] != int(PATTERN.flags)
        ):
            raise ValueError(
                "Pre-tokenization pattern mismatch"
            )

        tokenizer = cls()

        # 256 个基础 Token 已由 __init__ 初始化

        for left, right, new_id in data["merges"]:

            if (
                new_id != len(tokenizer.vocab)
                or left not in tokenizer.vocab
                or right not in tokenizer.vocab
                or (left, right) in tokenizer.merges
            ):
                raise ValueError("Invalid merge rule")

            tokenizer.vocab[new_id] = (
                tokenizer.vocab[left]
                + tokenizer.vocab[right]
            )

            tokenizer.merges[(left, right)] = new_id

        tokenizer._append_special_tokens()

        if tokenizer.special_tokens != data["special_tokens"]:
            raise ValueError("Special tokens mismatch")

        if len(tokenizer) != data["vocab_size"]:
            raise ValueError("Vocabulary size mismatch")

        return tokenizer
