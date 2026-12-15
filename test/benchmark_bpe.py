
"""Compare BPE V2 and V3."""

import random
import time

from byte_bpe_v2 import (
ByteBPETokenizer as BPEV2
)

from byte_bpe_v3 import (
ByteBPETokenizer as BPEV3
)


rng = random.Random(42)

words = [
    "人工智能",
    "机器学习",
    "深度学习",
    "神经网络",
    "大语言模型",
    "自然语言处理",
    "训练",
    "推理",
    "数据",
    "参数",
    "计算",
    "显存",
]

# 构造具有大量不同组合的测试语料
texts = [
    "".join(
        rng.choices(words, k=8)
    ) + "。"
    for _ in range(3000)
]

VOCAB_SIZE = 1024


# ==========================================
# V2
# ==========================================

v2 = BPEV2()

start = time.perf_counter()

v2.train(
    texts=texts,
    vocab_size=VOCAB_SIZE
)

v2_time = time.perf_counter() - start


# ==========================================
# V3
# ==========================================

v3 = BPEV3()

start = time.perf_counter()

v3.train(
    texts=texts,
    vocab_size=VOCAB_SIZE,
    debug=False
)

v3_time = time.perf_counter() - start


# ==========================================
# Correctness
# ==========================================

assert v2.vocab == v3.vocab

assert v2.merges == v3.merges

test_texts = [
    "人工智能和深度学习",
    "机器学习与神经网络",
    "RTX 4060 8GB",
    "😀🚀",
    "龘",
    "",
] + texts[:100]

for text in test_texts:

    ids_v2 = v2.encode(text)
    ids_v3 = v3.encode(text)

    assert ids_v2 == ids_v3

    assert v2.decode(ids_v2) == text
    assert v3.decode(ids_v3) == text


# ==========================================
# Benchmark Results
# ==========================================

print("\n" + "=" * 50)
print("BENCHMARK RESULTS")
print("=" * 50)

print("Documents:", len(texts))

print(
    "Source bytes:",
    sum(
        len(text.encode("utf-8"))
        for text in texts
    )
)

print("Actual vocabulary:", len(v3.vocab))
print("Actual merges:", len(v3.merges))

print(f"V2 seconds: {v2_time:.3f}")
print(f"V3 seconds: {v3_time:.3f}")

print(f"Speedup: {v2_time / v3_time:.2f}x")

print("Vocabulary identical: True")
print("Merge Rules identical: True")
print("Encode identical: True")
print("Round-trip passed: True")
