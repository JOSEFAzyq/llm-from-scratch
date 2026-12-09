"""analyze_corpus module."""
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
import numpy as np

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data/raw/chinese-cosmopedia/data"
)

files = sorted(DATA_DIR.glob("*.parquet"))

source_counter = Counter()
format_counter = Counter()

total_chars = 0
total_samples = 0
empty_count = 0

scores = []
lengths = []

# 首次实验只统计每个文件的前 2000 条
MAX_SAMPLES = 2000

for file in files:

    parquet_file = pq.ParquetFile(file)

    count = 0

    for batch in parquet_file.iter_batches(
        batch_size=512
    ):

        for sample in batch.to_pylist():
            if count >= MAX_SAMPLES:
                break

            count += 1

            text = sample["text"]
            score = sample["score"]
            source = sample["source"]
            data_format = sample["data_format"]

            # TODO 1: 统计样本数量
            total_samples+=1
            
            # TODO 2: 判断是否为空文本
            # 空文本计数后跳过
            if not text or not text.strip():
                empty_count+=1
                continue

            # TODO 3: 统计字符数量和长度
            total_chars += len(text)
            lengths.append(len(text))

            # TODO 4: 统计 source
            source_counter[source]+=1

            # TODO 5: 统计 data_format
            format_counter[data_format]+=1

            # TODO 6: 保存非空 score
            if score is not None:
                scores.append(score)

        if count >= MAX_SAMPLES:
            break

# TODO 7: 输出统计结果
print(f"样本总户数: {total_samples}")
print(f"空文本数量: {empty_count}")
print(f"总字数数量: {total_chars}")

print(f"平均文本长度: {np.mean(lengths):.2f}")
print(f"最短文本长度: {min(lengths)}")
print(f"最长文本长度: {max(lengths)}")
print(f"文本长度分布: {np.percentile(lengths,[25,50,75,90,99])}")

print(f"score 最小值: {min(scores)}")
print(f"score 最大值: {max(scores)}")
print(f"score 平均值: {np.mean(scores)}")
print("Score Percentiles:",
      np.percentile(scores, [25, 50, 75, 90, 99]))

print("-"*50)
print(f"source分布: {source_counter}")
print("-"*50)
print(f"data format: {format_counter}")
