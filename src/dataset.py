
"""GPT dataset module."""

import numpy as np
import torch
from torch.utils.data import Dataset


class GPTDataset(Dataset):
    def __init__(
        self,
        bin_path: str,
        block_size: int,
        num_samples: int
    ):
        self.data = np.memmap(
            bin_path,
            dtype=np.uint16,
            mode="r"
        )
        self.block_size = block_size
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        start = np.random.randint(
            0,
            len(self.data) - self.block_size - 1
        )

        chunk = self.data[
            start:start + self.block_size + 1
            ].astype(np.int64)

        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])

        return x, y
