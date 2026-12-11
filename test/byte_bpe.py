
"""Byte-level BPE Tokenizer."""

from collections import Counter
import re


PATTERN = re.compile(
    r"[\u4e00-\u9fff]+"
    r"|[a-zA-Z]+"
    r"|[0-9]+"
    r"|\s+"
    r"|[^\s]"
)


def pre_tokenize(text: str) -> list[str]:
    return PATTERN.findall(text)

def get_pair_counts(
    corpus: list[list[bytes]]
) -> Counter:

    counts = Counter()

    for tokens in corpus:
        counts.update(zip(tokens, tokens[1:]))

    return counts


def merge_pair(
    tokens: list[bytes],
    pair: tuple[bytes, bytes]
) -> list[bytes]:

    result = []
    i = 0

    while i < len(tokens):
        if (
            i < len(tokens) - 1
            and (tokens[i], tokens[i + 1]) == pair
        ):
            result.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result


def text_to_bytes(text: str) -> list[bytes]:
    return [
        bytes([b])
        for b in text.encode("utf-8")
    ]


class ByteBPETokenizer:

    def __init__(self):

        # 固定的 256 个基础 Token
        self.vocab: dict[bytes, int] = {
            bytes([i]): i
            for i in range(256)
        }

        self.inverse_vocab = {
            idx: token
            for token, idx in self.vocab.items()
        }

        self.merges: list[
            tuple[bytes, bytes]
            ] = []

    def train(
        self,
        texts: list[str],
        vocab_size: int
    ) -> None:

        if vocab_size < 256:
            raise ValueError("词表不能小于 256")

        corpus = [
            text_to_bytes(text)
            for text in texts
        ]

        # 重新初始化词表
        self.vocab = {
            bytes([i]): i
            for i in range(256)
        }

        self.merges = []

        while len(self.vocab) < vocab_size:

            counts = get_pair_counts(corpus)

            if not counts:
                break

            best_pair, frequency = (
                counts.most_common(1)[0]
            )
            new_token = (
                best_pair[0] + best_pair[1]
            )

            corpus = [
                text_to_bytes(piece)
                for text in texts
                for piece in pre_tokenize(text)
            ]

            self.merges.append(best_pair)

            if new_token not in self.vocab:
                self.vocab[new_token] = len(
                    self.vocab
                )

        self.inverse_vocab = {
            idx: token
            for token, idx in self.vocab.items()
        }

    def tokenize(self, text: str) -> list[bytes]:

        result = []

        for piece in pre_tokenize(text):

            tokens = text_to_bytes(piece)

            for pair in self.merges:
                tokens = merge_pair(tokens, pair)

            result.extend(tokens)

        return result

    def encode(self, text: str) -> list[int]:

        return [
            self.vocab[token]
            for token in self.tokenize(text)
        ]

    def decode(self, ids: list[int]) -> str:

        raw_bytes = b"".join(
            self.inverse_vocab[idx]
            for idx in ids
        )

        return raw_bytes.decode("utf-8")


if __name__ == "__main__":

    texts = [
        "人工智能",
        "人工智能模型",
        "人工智能技术",
        "智能模型",
    ]

    tokenizer = ByteBPETokenizer()

    tokenizer.train(
        texts=texts,
        vocab_size=280
    )

    test_texts = [
        "人工智能模型",
        "人工智能技术",
        "我喜欢人工智能",
        "Hello World",
        "こんにちは",
        "😀🚀",
        "龘",
        "",
    ]

    for text in test_texts:

        tokens = tokenizer.tokenize(text)
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        print("-" * 50)
        print("Original:", text)
        print("Bytes:", len(text.encode("utf-8")))
        print("Tokens:", tokens)
        print("Token IDs:", ids)
        print("Token Count:", len(ids))
        print("Decoded:", decoded)

        assert text == decoded

    print("\nVocabulary Size:", len(tokenizer.vocab))
    print("Merge Count:", len(tokenizer.merges))
    print("全部测试通过")
