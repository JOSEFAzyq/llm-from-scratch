
"""Train Chinese Byte-level BPE tokenizer."""

from pathlib import Path
import json
import time

from tokenizers import Tokenizer, Regex
from tokenizers import models, trainers
from tokenizers import pre_tokenizers, decoders

from transformers import PreTrainedTokenizerFast


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = (
    ROOT / "data/tokenizer_corpus/train.jsonl"
)

OUTPUT_DIR = ROOT / "data/tokenizers"

VOCAB_SIZES = [4096, 8192, 16384]

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
]


# 中文、其他字母、数字、空白、其他字符
PATTERN = (
    r"\p{Han}+"
    r"|[\p{L}\p{M}]+"
    r"|\p{N}{1,3}"
    r"|\s+"
    r"|[^\s]"
)


def text_iterator():

    with open(
        TRAIN_PATH,
        encoding="utf-8"
    ) as file:

        for line in file:

            record = json.loads(line)

            yield record["text"]


def train_tokenizer(vocab_size: int):

    tokenizer = Tokenizer(
        models.BPE(
            unk_token="<unk>"
        )
    )

    # 1. 预切分 + 字节映射
    tokenizer.pre_tokenizer = (
        pre_tokenizers.Sequence([
            pre_tokenizers.Split(
                Regex(PATTERN),
                behavior="isolated"
            ),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False,
                use_regex=False
            )
        ])
    )

    # 2. 字节级 Decoder
    tokenizer.decoder = decoders.ByteLevel()

    # 3. BPE 训练配置
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=(
            pre_tokenizers.ByteLevel.alphabet()
        ),
        show_progress=True
    )

    start = time.perf_counter()

    # 4. 训练
    tokenizer.train_from_iterator(
        text_iterator(),
        trainer=trainer
    )

    elapsed = time.perf_counter() - start

    # 5. 封装为 Transformers Tokenizer
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        additional_special_tokens=[
            "<system>",
            "<user>",
            "<assistant>"
        ],
        clean_up_tokenization_spaces=False
    )

    # 6. 保存
    save_dir = (
        OUTPUT_DIR / f"byte_bpe_{vocab_size}"
    )

    fast_tokenizer.save_pretrained(
        str(save_dir)
    )

    print("=" * 50)
    print("Target vocab:", vocab_size)
    print("Actual vocab:", len(fast_tokenizer))
    print("Training seconds:", elapsed)
    print("Saved to:", save_dir)

    return fast_tokenizer


if __name__ == "__main__":

    for vocab_size in VOCAB_SIZES:

        train_tokenizer(vocab_size)
