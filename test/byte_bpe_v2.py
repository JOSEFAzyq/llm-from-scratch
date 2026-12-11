
"""Byte-level BPE V2.

Features:
    - Integer token IDs
    - Pre-tokenization
    - Frequency-weighted corpus
    - Rank-based encoding
"""

import re
import time

from collections import Counter


# ==========================================
# 1. Pre-tokenization
# ==========================================

PATTERN = re.compile(
    r"[\u4e00-\u9fff]+"
    r"|[a-zA-Z]+"
    r"|[0-9]{1,3}"
    r"|\s+"
    r"|[^\s]"
)


def pre_tokenize(text: str) -> list[str]:

    return PATTERN.findall(text)


# ==========================================
# 2. Weighted Pair Counting
# ==========================================

def get_pair_counts(
    corpus: Counter[tuple[int, ...]]
) -> Counter:

    counts = Counter()

    for tokens, frequency in corpus.items():

        for pair in zip(tokens, tokens[1:]):

            counts[pair] += frequency

    return counts


# ==========================================
# 3. Merge Pair
# ==========================================

def merge_pair(
    tokens: tuple[int, ...],
    pair: tuple[int, int],
    new_id: int
) -> tuple[int, ...]:

    result = []
    i = 0

    while i < len(tokens):

        if (
            i < len(tokens) - 1
            and (tokens[i], tokens[i + 1]) == pair
        ):

            result.append(new_id)
            i += 2

        else:

            result.append(tokens[i])
            i += 1

    return tuple(result)


# ==========================================
# 4. Byte-level BPE
# ==========================================

class ByteBPETokenizer:

    def __init__(self):

        # ID -> Bytes
        self.vocab: dict[int, bytes] = {
            i: bytes([i])
            for i in range(256)
        }

        # Pair -> New ID
        self.merges: dict[
            tuple[int, int], int
            ] = {}


    def train(
        self,
        texts,
        vocab_size: int,
        min_frequency: int = 2
    ) -> None:

        if vocab_size < 256:
            raise ValueError(
                "Vocabulary size must be >= 256"
            )

        if min_frequency < 1:
            raise ValueError(
                "min_frequency must be >= 1"
            )

        # 为啥要重新初始化一次
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.merges = {}

        # ----------------------------------
        # 1. 构建加权语料
        # ----------------------------------

        corpus = Counter()

        total_pieces = 0

        # 遍历训练语料 
        for text in texts:

            #  预分割,防止不合理学习,这里用正则
            for piece in pre_tokenize(text):

                # 分割结果中的每一部分.转为token
                tokens = tuple(
                    piece.encode("utf-8")
                )

                # 记录分割后的语料.  以 counter 的形式保存
                corpus[tokens] += 1

                # 记录分割数量
                total_pieces += 1

        print("Total pieces:", total_pieces)
        print("Unique pieces:", len(corpus))

        start = time.perf_counter()

        # ----------------------------------
        # 2. BPE 训练循环
        # ----------------------------------

        while len(self.vocab) < vocab_size:

            # 获取 pair 统计
            counts = get_pair_counts(corpus)

            if not counts:
                break

            # 频率优先
            # 同频时按 Pair ID 排序  骚操作.  p = (131,189)  -counts[p] = -60
            best_pair = min(
                counts,
                key=lambda p: (-counts[p], p)
            )

            # 找到出现频率最高的
            frequency = counts[best_pair]

            if frequency < min_frequency:
                break

            # 获取新id
            new_id = len(self.vocab)

            # 保存新 Token 对应的真实字节
            self.vocab[new_id] = (
                self.vocab[best_pair[0]]
                + self.vocab[best_pair[1]]
            )

            # 保存合并规则
            self.merges[best_pair] = new_id

            # ----------------------------------
            # 3. 更新加权语料
            # ----------------------------------

            # 根据本次合并规则,合并语料.
            new_corpus = Counter()

            # 遍历所有语料,进行合并
            for tokens, count in corpus.items():

                # 获取每条语料合并结果
                merged = merge_pair(
                    tokens,
                    best_pair,
                    new_id
                )

                new_corpus[merged] += count
            # 更新
            corpus = new_corpus

            if (
                new_id < 270
                or new_id % 100 == 0
            ):

                print(
                    f"ID={new_id}, "
                    f"Pair={best_pair}, "
                    f"Frequency={frequency}, "
                    f"Bytes={self.vocab[new_id]!r}"
                )

        elapsed = time.perf_counter() - start

        print("Vocab size:", len(self.vocab))
        print("Merge count:", len(self.merges))
        print(f"Train seconds: {elapsed:.3f}")

    # ======================================
    # 5. Encode
    # ======================================

    def encode_piece(
        self,
        piece: str
    ) -> list[int]:
        # 这里要处理一个问题,文本如何拆分.

        # 文本转为编码,也就是 tokens
        tokens = tuple(piece.encode("utf-8"))

        while len(tokens) >= 2:

            best_pair = None
            best_rank = float("inf")

            # 只寻找当前文本中存在的 Pair  找到分数最低的pair  最低意味最底层
            for pair in zip(tokens, tokens[1:]):

                rank = self.merges.get(pair)

                if (
                    rank is not None
                    and rank < best_rank
                ):

                    best_pair = pair
                    best_rank = rank

            # 当前序列已无法继续合并
            if best_pair is None:
                break

            tokens = merge_pair(
                tokens,
                best_pair,
                self.merges[best_pair]
            )

        return list(tokens)

    def encode(self, text: str) -> list[int]:

        result = []
        # 输入文本,先预分割
        for piece in pre_tokenize(text):
            # 分割后的文本转token
            result.extend(
                self.encode_piece(piece)
            )

        return result

    # ======================================
    # 6. Decode
    # ======================================

    def decode(self, ids: list[int]) -> str:

        raw_bytes = b"".join(
            self.vocab[idx]
            for idx in ids
        )

        return raw_bytes.decode("utf-8")

    # ======================================
    # 7. Debug
    # ======================================

    def inspect_tokens(
        self,
        ids: list[int]
    ) -> list[bytes]:

        return [
            self.vocab[idx]
            for idx in ids
        ]


# ==========================================
# 8. Tests
# ==========================================

if __name__ == "__main__":

    # Pair 频率加权测试
    corpus = Counter({
        (1, 2, 3): 4,
        (1, 2, 4): 2
    })

    assert get_pair_counts(corpus) == Counter({
        (1, 2): 6,
        (2, 3): 4,
        (2, 4): 2
    })

    # 非重叠合并测试
    assert merge_pair(
        (1, 1, 1),
        (1, 1),
        256
    ) == (256, 1)

    assert merge_pair(
        (),
        (1, 2),
        256
    ) == ()

    texts = [
        "人工智能",
        "人工智能模型",
        "人工智能技术",
        "智能模型",
        "人工智能正在改变世界。",
        "我正在学习人工智能。",
        "RTX 4060 LLM",
    ] * 10

    tokenizer = ByteBPETokenizer()

    tokenizer.train(
        texts=texts,
        vocab_size=320,
        min_frequency=2
    )

    test_texts = [
        "人工智能模型",
        "我喜欢人工智能",
        "机器学习与深度学习",
        "RTX 4060 8GB",
        "Hello World",
        "こんにちは",
        "😀🚀",
        "龘",
        "123456789",
        "你好\n世界\tAI",
        ""
    ]

    for text in test_texts:

        assert "".join(
            pre_tokenize(text)
        ) == text

        ids = tokenizer.encode(text)

        decoded = tokenizer.decode(ids)

        print("-" * 50)
        print("Original:", repr(text))
        print("IDs:", ids)
        print(
            "Tokens:",
            tokenizer.inspect_tokens(ids)
        )
        print("Token count:", len(ids))
        print("Decoded:", repr(decoded))

        assert decoded == text

    print("\n全部测试通过")
