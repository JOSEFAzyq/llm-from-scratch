import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "../data/tokenized/tokenizer",
    trust_remote_code=True
)

class GPTDataset(Dataset):
    def __init__(self,bin_path:str,block_size:int,num_samples:int):
        self.data = np.memmap(bin_path,dtype=np.uint16,mode="r")
        self.block_size = block_size
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        start = np.random.randint(0,len(self.data)-self.block_size-1)
        chunk = self.data[start:start+self.block_size+1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x,y


block_size = 128
batch_size = 16

num_samples = batch_size * 4

train_dataset = GPTDataset(bin_path="../data/tokenized/train.bin",block_size=block_size,num_samples=num_samples)
train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=False,num_workers=0)

x, y = next(iter(train_loader))

print("X shape:", x.shape)
print("Y shape:", y.shape)
print("X dtype:", x.dtype)
print("Y dtype:", y.dtype)

print("X[0]:", x[0][:10])
print("Y[0]:", y[0][:10])

assert torch.equal(x[:, 1:], y[:, :-1])

print("数据对齐检查通过")

# 将 Token ID 转换回中文
# 只取前 10 个 Token
x_tokens = x[0][:10].tolist()
y_tokens = y[0][:10].tolist()

print("X 前 10 个 Token:", x_tokens)
print("Y 前 10 个 Token:", y_tokens)

# 分别解码
x_text = tokenizer.decode(x_tokens)
y_text = tokenizer.decode(y_tokens)

print("\nX 解码结果：", x_text)
print("Y 解码结果：", y_text)

assert torch.equal(x[:, 1:], y[:, :-1])
print("\n数据对齐检查通过")
