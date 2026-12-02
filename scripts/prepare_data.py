
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer


# ============================================================
# 1. 配置
# ============================================================

DATA_DIR = Path("./data/tinystories_zh/data")
OUTPUT_DIR = Path("./data/tokenized")

TOKENIZER_NAME = "Morton-Li/QiTianTokenizer-Tiny"

PARQUET_BATCH_SIZE = 1000
VAL_RATIO = 0.05
RANDOM_SEED = 42

DTYPE = np.uint16


# ============================================================
# 2. 加载 Tokenizer
# ============================================================

print("加载 Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_NAME,
    trust_remote_code=True
)

vocab_size = len(tokenizer)
eos_token_id = tokenizer.eos_token_id

assert eos_token_id is not None, "Tokenizer 没有 EOS Token"
assert vocab_size <= 65536, "词表过大，不能使用 uint16"

print("词表大小:", vocab_size)
print("EOS Token:", tokenizer.eos_token)
print("EOS ID:", eos_token_id)


# ============================================================
# 3. 获取 Parquet 文件
# ============================================================

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

assert parquet_files, f"没有找到 Parquet 文件: {DATA_DIR}"

total_rows = sum(
    pq.ParquetFile(path).metadata.num_rows
    for path in parquet_files
)

print("Parquet 文件数量:", len(parquet_files))
print("总文章数量:", total_rows)


# ============================================================
# 4. 初始化输出
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_path = OUTPUT_DIR / "train.bin"
val_path = OUTPUT_DIR / "val.bin"

# 每次重新执行都覆盖旧文件
rng = random.Random(RANDOM_SEED)

train_articles = 0
val_articles = 0
skipped_articles = 0

train_tokens = 0
val_tokens = 0

# 保存 Tokenizer，保证训练和推理使用同一套映射
tokenizer.save_pretrained(OUTPUT_DIR / "tokenizer")


# ============================================================
# 5. 流式读取、划分、编码和保存
# ============================================================

print("\n开始处理语料...")

with open(train_path, "wb") as train_file, \
open(val_path, "wb") as val_file:

    with tqdm(total=total_rows, desc="Processing") as pbar:

        for parquet_path in parquet_files:

            print(f"\n正在处理: {parquet_path.name}")

            parquet_file = pq.ParquetFile(parquet_path)

            for batch in parquet_file.iter_batches(
                batch_size=PARQUET_BATCH_SIZE,
                columns=["text"]
            ):

                texts = batch.column("text").to_pylist()

                # 过滤空文章
                valid_texts = []

                for text in texts:
                    if text is None or not text.strip():
                        skipped_articles += 1
                    else:
                        valid_texts.append(text)

                # 批量 Tokenizer 编码
                encoded = tokenizer(
                    valid_texts,
                    add_special_tokens=False,
                    return_attention_mask=False,
                    return_token_type_ids=False
                )

                train_buffer = []
                val_buffer = []

                # 按文章划分
                for token_ids in encoded["input_ids"]:

                    # 每篇文章独立追加 EOS
                    token_ids.append(eos_token_id)

                    # 随机决定文章归属
                    if rng.random() < VAL_RATIO:
                        val_buffer.extend(token_ids)
                        val_articles += 1
                    else:
                        train_buffer.extend(token_ids)
                        train_articles += 1

                # 批量写入二进制文件
                if train_buffer:
                    train_array = np.asarray(
                        train_buffer,
                        dtype=DTYPE
                    )

                    train_array.tofile(train_file)
                    train_tokens += len(train_array)

                if val_buffer:
                    val_array = np.asarray(
                        val_buffer,
                        dtype=DTYPE
                    )

                    val_array.tofile(val_file)
                    val_tokens += len(val_array)

                pbar.update(len(texts))


# ============================================================
# 6. 保存元数据
# ============================================================

metadata = {
    "tokenizer_name": TOKENIZER_NAME,
    "vocab_size": vocab_size,
    "eos_token_id": eos_token_id,
    "dtype": str(np.dtype(DTYPE)),
    "val_ratio": VAL_RATIO,
    "random_seed": RANDOM_SEED,
    "train_articles": train_articles,
    "val_articles": val_articles,
    "skipped_articles": skipped_articles,
    "train_tokens": train_tokens,
    "val_tokens": val_tokens,
    "train_file": train_path.name,
    "val_file": val_path.name
}

with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=4)


# ============================================================
# 7. 输出统计结果
# ============================================================

print("\n" + "=" * 50)
print("数据处理完成")
print("=" * 50)

print(f"Train 文章数: {train_articles:,}")
print(f"Val 文章数: {val_articles:,}")
print(f"跳过文章数: {skipped_articles:,}")

print(f"Train Token 数: {train_tokens:,}")
print(f"Val Token 数: {val_tokens:,}")

print(
    f"Train 文件大小: "
    f"{train_path.stat().st_size / 1024 / 1024:.2f} MB"
)

print(
    f"Val 文件大小: "
    f"{val_path.stat().st_size / 1024 / 1024:.2f} MB"
)

print("输出目录:", OUTPUT_DIR)
