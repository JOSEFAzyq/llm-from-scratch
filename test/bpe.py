
"""Character-level BPE Tokenizer."""

from collections import Counter


def get_pair_counts(
    corpus: list[list[str]]
) -> Counter:
    """统计整个语料中的相邻 Token Pair。"""

    pair_counter = Counter()

    for tokens in corpus:
        pair_counter.update(zip(tokens, tokens[1:]))

    return pair_counter


def merge_pair(
    tokens: list[str],
    pair: tuple[str, str]
) -> list[str]:
    """从左到右进行非重叠合并。"""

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


class BPETokenizer:

    def __init__(self):
        # Token -> ID
        self.vocab: dict[str, int] = {}

        # ID -> Token
        self.inverse_vocab: dict[int, str] = {}

        # 按训练顺序保存合并规则
        self.merges: list[tuple[str, str]] = []

    def train(
        self,
        texts: list[str],
        vocab_size: int
    ) -> None:
        """训练 BPE 词表及合并规则。"""

        # 1. 将文本拆成字符序列
        corpus = [list(text) for text in texts]
        print(f"初始corpus: {corpus}")
        # 2. 构建初始字符词表
        chars = sorted({
            char
            for text in texts
            for char in text
        })

        if vocab_size < len(chars):
            raise ValueError("目标词表小于初始字符词表")

        self.vocab = {
            char: idx
            for idx, char in enumerate(chars)
        }

        self.merges = []

        # 3. 不断合并最高频 Pair
        while len(self.vocab) < vocab_size:

            pair_counts = get_pair_counts(corpus)

            # 没有可以继续合并的 Pair
            if not pair_counts:
                break

            best_pair, frequency = (
                pair_counts.most_common(1)[0]
            )
            print(f"best pair {best_pair}")
            new_token = best_pair[0] + best_pair[1]

            # 4. 对整个语料应用合并规则
            corpus = [
                merge_pair(tokens, best_pair)
                for tokens in corpus
            ]
            print(f"合并后corpus: {corpus}")

            # 5. 保存合并规则
            self.merges.append(best_pair)

            # 6. 将新 Token 加入词表
            if new_token not in self.vocab:
                self.vocab[new_token] = len(self.vocab)

            print(
                f"Merge: {best_pair} -> {new_token}, "
                f"Frequency: {frequency}, "
                f"Vocab Size: {len(self.vocab)}"
            )

        # 7. 构建反向词表
        self.inverse_vocab = {
            idx: token
            for token, idx in self.vocab.items()
        }

    def tokenize(self, text: str) -> list[str]:
        """按照训练时的合并顺序切分文本。"""

        tokens = list(text)
        for pair in self.merges:
            tokens = merge_pair(tokens, pair)
        return tokens

    def encode(self, text: str) -> list[int]:
        """文本 -> Token IDs。"""

        tokens = self.tokenize(text)

        return [
            self.vocab[token]
            for token in tokens
        ]

    def decode(self, ids: list[int]) -> str:
        """Token IDs -> 文本。"""

        return "".join(
            self.inverse_vocab[idx]
            for idx in ids
        )


if __name__ == "__main__":

    texts = [
        "人工智能",
        "人工智能模型",
        "人工智能技术",
        "智能模型",
    ]

    tokenizer = BPETokenizer()

    tokenizer.train(
        texts=texts,
        vocab_size=12
    )

    print("\nVocabulary:")
    print(tokenizer.vocab)

    print("\nMerge Rules:")
    print(tokenizer.merges)

    text = "人工智能模型"

    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print("\nOriginal:", text)
    print("Tokens:", tokens)
    print("Token IDs:", ids)
    print("Decoded:", decoded)

    # Round-trip 测试
    for text in texts:
        assert tokenizer.decode(
            tokenizer.encode(text)
        ) == text

    # merge_pair 边界测试
    assert merge_pair([], ("a", "b")) == []
    assert merge_pair(["a"], ("a", "b")) == ["a"]
    assert merge_pair(
        ["a", "a", "a"], ("a", "a")
    ) == ["aa", "a"]

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""

    print("\n全部测试通过")
