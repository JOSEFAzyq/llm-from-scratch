"""inspect_corpus module."""
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("../data/raw/chinese-cosmopedia/data")
files = sorted(DATA_DIR.glob("*.parquet"))

total_rows = 0
total_size = 0

for file in files:
    parquet_file =pq.ParquetFile(file)
    rows = parquet_file.metadata.num_rows
    size = file.stat().st_size

    total_rows +=rows
    total_size +=size

    print(f"文件:{file.name}")
    print(f"样本数量:{rows:,}")
    print(f"文件大小:{size/1024**3:.2f} Gib")
    print("-"*50)

print(f"文件数量: {len(files)}")
print(f"总样本数量: {total_rows}")
print(f"总文件大小: {total_size/1024**3:.2f} Gib")


if files:
    parquet_file = pq.ParquetFile(files[0])

    print("\n 数据结构")
    print(parquet_file.schema)

    batch = next(
        parquet_file.iter_batches(batch_size=3)
    )

    samples = batch.to_pylist()

    for index,sample in enumerate(samples):
        print(f"\n 样本: {index+1}")
        print(sample.keys())
        print(sample)
        print("-"*50)
