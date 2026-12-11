
"""Prepare fixed tokenizer training and validation corpus."""

from pathlib import Path
import random
import json

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = (
    ROOT / "data/raw/chinese-cosmopedia/data"
)

OUTPUT_DIR = ROOT / "data/tokenizer_corpus"

TRAIN_SIZE = 50_000
VAL_SIZE = 2_000
SEED = 42


def main():

    files = sorted(DATA_DIR.glob("*.parquet"))

    assert files, "没有找到 Parquet 文件"

    row_counts = [
        pq.ParquetFile(file).metadata.num_rows
        for file in files
    ]

    total_rows = sum(row_counts)

    rng = random.Random(SEED)

    # 随机选择原始文档行号
    selected = rng.sample(
        range(total_rows),
        TRAIN_SIZE + VAL_SIZE
    )

    train_indices = set(selected[:TRAIN_SIZE])
    val_indices = set(selected[TRAIN_SIZE:])

    assert not train_indices & val_indices

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_count = 0
    val_count = 0
    global_index = 0

    with (
        open(
            OUTPUT_DIR / "train.jsonl",
            "w",
            encoding="utf-8"
        ) as train_file,
        open(
            OUTPUT_DIR / "val.jsonl",
            "w",
            encoding="utf-8"
        ) as val_file
    ):

        for file in files:

            print("Processing:", file.name)

            parquet = pq.ParquetFile(file)

            for batch in parquet.iter_batches(
                batch_size=512,
                columns=["text"]
            ):
                texts = batch.column(0).to_pylist()
                for text in texts:

                    index = global_index
                    global_index += 1

                    if not text or not text.strip():
                        continue

                    if index in train_indices:

                        record = {
                            "id": index,
                            "text": text
                        }

                        train_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        train_count += 1

                    elif index in val_indices:

                        record = {
                            "id": index,
                            "text": text
                        }

                        val_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        val_count += 1

    metadata = {
        "seed": SEED,
        "total_source_rows": total_rows,
        "train_size": train_count,
        "val_size": val_count,
        "source_files": [
            {
                "name": file.name,
                "rows": rows
            }
            for file, rows in zip(files, row_counts)
        ]
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Train:", train_count)
    print("Val:", val_count)
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
