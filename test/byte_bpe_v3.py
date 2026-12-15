
"""Optimized Byte-level BPE V3.

Optimizations:
    1. Pair inverted index
    2. Incremental pair counting
    3. Heap priority queue
    4. Lazy deletion
"""

import heapq
import time

from collections import Counter, defaultdict

from byte_bpe_v2 import (
ByteBPETokenizer as ByteBPEV2,
pre_tokenize,
merge_pair,
)


class ByteBPETokenizer(ByteBPEV2):

    def train(
        self,
        texts,
        vocab_size: int,
        min_frequency: int = 2,
        debug: bool = False
    ) -> None:

        if vocab_size < 256:
            raise ValueError(
                "Vocabulary size must be >= 256"
            )

        if min_frequency < 1:
            raise ValueError(
                "min_frequency must be >= 1"
            )

        start = time.perf_counter()

        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.merges = {}

        # ==================================
        # 1. 构建频率加权语料
        # ==================================

        # 通过计数器来记录语料,可以方便统计频率   token => frequent
        corpus = Counter()

        # 预分割语料,转 utf-8 token
        for text in texts:

            for piece in pre_tokenize(text):

                tokens = tuple(
                    piece.encode("utf-8")
                )

                corpus[tokens] += 1

        # 固定 Sequence ID    语料文本的临时序号
        sequences = list(corpus.keys()) # 语料              [序号=>tokens]  每个序号的组成tokens
        frequencies = list(corpus.values()) # 语料中文本出现的频率  [序号=>频率]   每个序号出现的频率

        total_pieces = sum(frequencies)

        print("Total pieces:", total_pieces)
        print("Unique pieces:", len(sequences))

        # 原始 Counter 已不再需要
        # 这一步是建立了临时的 序号 对 语料和频率的 关系

        del corpus

        # ==================================
        # 2. 初始化全局 Pair 频率和倒排索引
        # ==================================

        pair_counts = Counter()   # 记录pair出现的频率

        pair_to_sequences = defaultdict(set) # 记录pair所在的序列

        # 遍历语料
        for seq_id, tokens in enumerate(sequences):

            frequency = frequencies[seq_id]  # 拿到语料出现的频率

            # 获取当前文本的所有 pair  此时 pair 由 2个 token 组成
            local_counts = Counter(
                zip(tokens, tokens[1:])
            )

            # 遍历当前文本 pair
            for pair, count in local_counts.items():

                # 统计 pair 出现的频率    [pair => 频率]
                pair_counts[pair] += (
                    # 小巧思
                    count * frequency  # 当前文本出现的 pair 次数 * 语料频率 = pair出现的总次数
                )
                # 记录 pair 出现过的序号. 倒排机制 [pair => 序号]
                pair_to_sequences[pair].add(
                    seq_id
                )
        # 这一步的目的是完成倒排前置 [pair => 序号] 以及 [pair => 频率] 之后可以直接通过pair来找到所在序号以及频率 空间换时间

        # ==================================
        # 3. 初始化 Heap
        # ==================================

        heap = [
            (-count, pair)
            for pair, count in pair_counts.items()
            if count > 0
        ]

        heapq.heapify(heap)

        init_elapsed = time.perf_counter() - start

        print("Initial pairs:", len(pair_counts))
        print(f"Init seconds: {init_elapsed:.3f}")
        # 这一步构建了堆,可以快速获取频率最大的pair  (用的最小堆,所以用了负数频率)  之后可以最低成本获取到频率最大的pair

        # 先分析bpe的目的是什么: 1. 找到高频词组  2. 合并词组[合并后的词组加入词表]  3. 循环直到满足词表数量,或者没有合适的词组(出现频太低)
        # 简单bpe会出现问题: 1. 高频词组需要循环查找 2. 合并词组需要循环 复杂度n^2   通过倒排来优化速度,主要是优化查找高频词组的速度(降低至建堆),以及词组所在语料.
        # bpe进化:  byte-level 表达能力  堆和懒删除 优化算法
        # 但是需要解决如何维护频率的问题. A和B两个词组合并成AB,出现次数为F(AB).但是这里会影响到任何A,B挨在一起的词组的频率. 比如DF(AB)E.AB合成C后,DFCE.那么FA和BE的组合频率也会受到影响.
        # 所以在本版本中. 需要遍历存在A,B词组的语料.记录合并前的词组频率以及合并后的词组频率,计算每个词组变化的数量,再更新到倒排索引中.

        # ==================================
        # 4. BPE 训练循环
        # ==================================

        merge_start = time.perf_counter()

        # 第一个循环条件是: 当已维护的词表数量小于要求词表数量
        while len(self.vocab) < vocab_size:

            # ------------------------------
            # 4.1 找到最高频的有效 Pair
            # ------------------------------

            best_pair = None
            best_frequency = 0

            # 不停的找到最大频率的pair,直到这个频率低于最小频率就停止
            while heap:

                # 拿到最高频的pair的频率负数和pair本身(可能是旧频率,所以需要全局对比一下)
                neg_count, pair = heapq.heappop(heap)

                # 从全局中获取真实频率.
                current_count = pair_counts.get(
                    pair, 0
                )

                # Lazy deletion 如果两者不相等,则说明该频率是旧的,跳过
                if -neg_count != current_count:
                    continue

                if current_count <= 0:
                    continue

                best_pair = pair
                best_frequency = current_count

                break

            if best_pair is None:
                break

            if best_frequency < min_frequency:
                break

            # 拿到出现频率最高的词组,准备合并

            # ------------------------------
            # 4.2 创建新 Token
            # ------------------------------

            # 为pair生成新的id
            new_id = len(self.vocab)

            # 新塞入到词库中  [id => bytes]
            self.vocab[new_id] = (
                self.vocab[best_pair[0]]
                + self.vocab[best_pair[1]]
            )

            # 塞入到合并规则中.  [pair => id]
            self.merges[best_pair] = new_id

            # 目前拿到了应该合并的pair.也就是出现频率最高的pair.
            # 那么接下来肯定要合并,然后也要修改pair出现的频率.

            # ------------------------------
            # 4.3 定位受影响的序列
            # ------------------------------

            # 通过字典找到 pair 存在哪些语料序号中
            affected_ids = list(
                pair_to_sequences[best_pair]
            )

            # 记录本轮频率发生变化的 Pair
            changed_pairs = set()

            # ------------------------------
            # 4.4 只合并受影响的序列
            # ------------------------------

            for seq_id in affected_ids:

                old_tokens = sequences[seq_id] # 受影响的语料
                frequency = frequencies[seq_id] # 受影响语料出现次数 , 之后计算频率乘以这个即可

                # 获取受影响序列的所有 pair.
                old_counts = Counter(
                    zip(
                        old_tokens,
                        old_tokens[1:]
                    )
                )

                # 合并词组,返回合并后的语料
                new_tokens = merge_pair(
                    old_tokens,
                    best_pair,
                    new_id
                )

                # 获取合并后的 pair 频率
                new_counts = Counter(
                    zip(
                        new_tokens,
                        new_tokens[1:]
                    )
                )

                # 保存合并后的序列
                # 更新语料
                sequences[seq_id] = new_tokens

                # --------------------------
                # 4.5 增量更新全局频率
                # --------------------------

                all_pairs = (
                    old_counts.keys()
                    | new_counts.keys()
                )

                # 遍历所有 受影响的 pair (合并前后语料的所有pair)
                for pair in all_pairs:

                    old_count = old_counts[pair]
                    new_count = new_counts[pair]

                    # 计算变化部分. 乘以频率来计算pair在所有语料中的变化
                    delta = (
                        new_count - old_count
                    ) * frequency

                    if delta != 0:
                        # 更新全局频率
                        pair_counts[pair] += delta
                        # 记录变化过的 pair
                        changed_pairs.add(pair)

                    # ----------------------
                    # 4.6 更新倒排索引
                    # ----------------------

                    # 第一种情况: 旧 pair 全部合并完,没有了
                    if old_count > 0 and new_count == 0:

                        # 全局 pair 所在语料字典中,删除 pair 在这个序号中的记录
                        pair_to_sequences[pair].discard(
                            seq_id
                        )

                        # 如果 pair 不存在任何语料中,则删除pair. 从此这个被合并的pair消失了.
                        if not pair_to_sequences[pair]:

                            del pair_to_sequences[pair]

                    # 第二种情况: 这是一个被合并出来的 pair,所以之前不存在.
                    elif old_count == 0 and new_count > 0:

                        # 新增合并出来的 pair 所在的语料
                        pair_to_sequences[pair].add(
                            seq_id
                        )

                    # 通用情况,旧 pair 只是减少,不是消失,此时索引关系不变,无需更新倒排索引.

            # ------------------------------
            # 4.7 更新 Heap
            # ------------------------------

            for pair in changed_pairs:

                count = pair_counts[pair]

                if count > 0:
                    # 小巧思,减少堆重建的次数.
                    # 这里如果是数量减少的 pair . 会同时存在 -旧次数,pair 和 -新次数,pair.  因为新次数<旧次数. 所以会旧次数会在新次数之上.
                    heapq.heappush(
                        heap,
                        (-count, pair)
                    )

                else:

                    if debug:
                        assert count == 0

                    del pair_counts[pair]

            # ------------------------------
            # 4.8 定期清理过期 Heap 记录
            # ------------------------------

            # 直到堆中元素超过 pair数量的4倍,则重建一次.
            if len(heap) > 4 * max(
                1, len(pair_counts)
            ):

                heap = [
                    (-count, pair)
                    for pair, count
                    in pair_counts.items()
                    if count > 0
                ]

                heapq.heapify(heap)

            # ------------------------------
            # 4.9 Debug 正确性验证
            # ------------------------------

            if debug:

                expected_counts = Counter()
                expected_index = defaultdict(set)

                for seq_id, tokens in enumerate(
                    sequences
                ):

                    freq = frequencies[seq_id]

                    for pair in zip(
                        tokens, tokens[1:]
                    ):

                        expected_counts[pair] += freq

                        expected_index[pair].add(
                            seq_id
                        )

                assert pair_counts == expected_counts, (
                    "Pair counts mismatch"
                )

                assert dict(pair_to_sequences) == dict(
                    expected_index
                ), "Inverted index mismatch"

            if new_id < 270 or new_id % 100 == 0:

                print(
                    f"ID={new_id}, "
                    f"Pair={best_pair}, "
                    f"Frequency={best_frequency}, "
                    f"Affected={len(affected_ids)}, "
                    f"Bytes={self.vocab[new_id]!r}"
                )

        merge_elapsed = (
            time.perf_counter() - merge_start
        )

        total_elapsed = (
            time.perf_counter() - start
        )

        print("=" * 50)
        print("Vocab size:", len(self.vocab))
        print("Merge count:", len(self.merges))
        print(f"Merge seconds: {merge_elapsed:.3f}")
        print(f"Total seconds: {total_elapsed:.3f}")


if __name__ == "__main__":

    texts = [
        "人工智能",
        "人工智能模型",
        "人工智能技术",
        "智能模型",
        "人工智能正在改变世界。",
        "我正在学习人工智能。",
        "RTX 4060 LLM",
        "aaaaa",
        "abababa",
    ] * 10

    tokenizer = ByteBPETokenizer()

    tokenizer.train(
        texts=texts,
        vocab_size=320,
        min_frequency=2,
        debug=True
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
        "aaaaaaa",
        "ababababa",
        "你好\n世界\tAI",
        ""
    ]

    for text in test_texts:

        ids = tokenizer.encode(text)

        decoded = tokenizer.decode(ids)

        assert decoded == text

        print("-" * 50)
        print("Original:", repr(text))
        print("Token IDs:", ids)
        print("Token Bytes:", tokenizer.inspect_tokens(ids))
        print("Token count:", len(ids))
        print("Decoded:", repr(decoded))

    print("\n全部测试通过")
