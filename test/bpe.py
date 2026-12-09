"""bpe module."""
from collections import Counter

corpus = [
    list("人工智能"),
    list("人工智能模型"),
    list("人工智能技术"),
    list("智能模型"),
]

pair_counter = Counter()

# TODO:
# 1. 遍历每一条文本
for tokens in corpus:
    for pair in zip(tokens,tokens[1:]):
        pair_counter[pair]+=1

# 2. 遍历文本中相邻的两个元素
# 3. 将两个元素组成 tuple
# 4. 统计 tuple 出现的次数

# print(pair_counter.most_common())

def merge_pair(
    tokens: list[str],
    pair: tuple[str, str]
) -> list[str]:

    result = []

    # TODO:
    # 遍历 tokens
    i = 0
    while i < len(tokens):
    # 判断当前两个相邻 Token 是否等于 pair
        if i<len(tokens)-1 and (tokens[i],tokens[i+1])== pair:
        # 如果匹配，则合并
            result.append(tokens[i]+tokens[i+1])
            i+=2
        else:
            # 如果不匹配，则保留当前 Token
            result.append(tokens[i])
            i+=1
    return result

assert merge_pair(
    list("人工智能模型"), ("智", "能")
) == ["人", "工", "智能", "模", "型"]

assert merge_pair(
    ["a", "b", "c"], ("b", "c")
) == ["a", "bc"]

assert merge_pair(
    ["a", "a", "a"], ("a", "a")
) == ["aa", "a"]

assert merge_pair(
    ["a", "a", "a", "a"], ("a", "a")
) == ["aa", "aa"]

assert merge_pair(
    ["a", "b"], ("x", "y")
) == ["a", "b"]

assert merge_pair(["a"], ("a", "b")) == ["a"]

assert merge_pair([], ("a", "b")) == []

print("merge_pair 全部测试通过")
