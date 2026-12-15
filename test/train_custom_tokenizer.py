
"""Train our custom BPE on real Chinese corpus."""

import argparse
import json
import random
import time

from pathlib import Path

import pyarrow.parquet as pq

from byte_bpe_final import ByteBPETokenizer


# ==========================================
# 1. 随机抽取训练集和验证集
# ==========================================

def sample_corpus(
    data_dir,
    train_docs,
    val_docs,
    seed=42
):

    if train_docs <= 0 or val_docs <= 0:
        raise ValueError("Sample sizes must be positive")

    files = sorted(
        Path(data_dir).rglob("*.parquet")
    )

    if not files:
        raise FileNotFoundError("No parquet files")

    row_counts = [
        pq.ParquetFile(path).metadata.num_rows
        for path in files
    ]

    total_rows = sum(row_counts)

    rng = random.Random(seed)

    selected = rng.sample(
        range(total_rows),
        train_docs + val_docs
    )

    train_ids = set(selected[:train_docs])
    val_ids = set(selected[train_docs:])

    assert not train_ids & val_ids

    train_texts = []
    val_texts = []

    global_id = 0

    for path in files:

        print("Reading:", path.name)

        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=512,
            columns=["text"]
        ):

            for text in batch.column(0).to_pylist():

                row_id = global_id
                global_id += 1

                if not isinstance(text, str):
                    continue

                if not text.strip():
                    continue

                if row_id in train_ids:
                    train_texts.append(text)

                elif row_id in val_ids:
                    val_texts.append(text)

    metadata = {
        "seed": seed,
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "train_docs": len(train_texts),
        "val_docs": len(val_texts),
        "source_files": [
            {
                "path": path.relative_to(
                    Path(data_dir)
                ).as_posix(),
                "rows": rows,
                "size_bytes": path.stat().st_size
            }
            for path, rows in zip(files, row_counts)
        ]
    }

    return train_texts, val_texts, metadata


# ==========================================
# 2. 评估 Tokenizer
# ==========================================

def evaluate(tokenizer, texts):

    total_chars = 0
    total_bytes = 0
    total_tokens = 0

    start = time.perf_counter()

    for text in texts:

        ids = tokenizer.encode(text)

        decoded = tokenizer.decode(ids)

        assert decoded == text, "Round-trip failed"

        total_chars += len(text)

        total_bytes += len(
            text.encode("utf-8")
        )

        total_tokens += len(ids)

    elapsed = time.perf_counter() - start

    if total_tokens == 0:
        raise ValueError("Empty validation corpus")

    return {
        "documents": len(texts),
        "vocab_size": len(tokenizer),
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,

        "chars_per_token": (
            total_chars / total_tokens
        ),

        "bytes_per_token": (
            total_bytes / total_tokens
        ),

        "byte_sequence_reduction": (
            1 - total_tokens / total_bytes
        ),

        "encode_decode_seconds": elapsed,

        "tokens_per_second": (
            total_tokens / elapsed
        ),

        "roundtrip_passed": True
    }


# ==========================================
# 3. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        required=True
    )

    parser.add_argument(
        "--train-docs",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--val-docs",
        type=int,
        default=200
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=4096
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    # 读取实验语料
    train_texts, val_texts, metadata = (
        sample_corpus(
            args.data_dir,
            args.train_docs,
            args.val_docs,
            args.seed
        )
    )

    print("Train docs:", len(train_texts))
    print("Val docs:", len(val_texts))

    if not train_texts or not val_texts:
        raise ValueError("Empty sampled corpus")

    # 正式训练
    tokenizer = ByteBPETokenizer()

    start = time.perf_counter()

    tokenizer.train(
        texts=train_texts,
        vocab_size=args.vocab_size,
        min_frequency=2,
        debug=False
    )

    train_seconds = time.perf_counter() - start

    # 保存
    ROOT = Path(__file__).resolve().parent.parent

    output_dir = (
        ROOT
        / "artifacts"
        / "tokenizers"
        / f"custom_{args.vocab_size}"
    )

    tokenizer_path = output_dir / "tokenizer.json"

    tokenizer.save(tokenizer_path)

    # 重新加载
    loaded = ByteBPETokenizer.load(tokenizer_path)

    assert loaded.vocab == tokenizer.vocab
    assert loaded.merges == tokenizer.merges
    assert loaded.special_tokens == tokenizer.special_tokens

    # 特殊 Token 验证
    text = "你好，人工智能！"

    ids = loaded.encode(text, add_eos=True)

    assert ids[-1] == loaded.eos_token_id

    assert loaded.decode(
        ids,
        skip_special_tokens=True
    ) == text

    # 字节覆盖能力验证
    for text in [
        "龘",
        "😀🚀",
        "こんにちは",
        "Hello World",
        "<eos>",
        "你好\n世界\tAI",
        ""
    ]:

        ids = loaded.encode(text)

        assert loaded.decode(ids) == text

        assert not (
            set(ids)
            & set(loaded.special_tokens.values())
        )

    # 在验证集上评估
    result = evaluate(
        loaded,
        val_texts
    )

    result["train_seconds"] = train_seconds

    result["target_vocab_size"] = args.vocab_size

    result["train_docs"] = len(train_texts)

    # 保存实验结果
    with (output_dir / "evaluation.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2
        )

    # 保存语料划分
    with (output_dir / "corpus_split.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 50)

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=4
    ))

    print("Saved to:", output_dir)


if __name__ == "__main__":
    main()
