r"""W01 D5 (part 1): train a small MLP on MNIST with the standard PyTorch loop.

Step 1: look at the data
Step 2: DataLoader - mini-batches and shuffling
Step 3: the model - 784 -> 256 -> 10
Step 4: the training loop - forward, loss, zero_grad, backward, step
Step 5: test accuracy

Data: the four MNIST .gz files in ../data/mnist (next to this repo, not committed).
Run:  ..\.venv\Scripts\python.exe w01-pytorch\mnist_train.py   (from the ai-infra-journey folder)
"""
import gzip
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
DATA = Path(__file__).resolve().parents[2] / "data" / "mnist"


# File parsing is given: skip the header bytes, the rest is raw uint8.
def load_images(name):
    with gzip.open(DATA / name, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return torch.from_numpy(raw.copy()).reshape(-1, 28, 28)


def load_labels(name):
    with gzip.open(DATA / name, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return torch.from_numpy(raw.copy()).long()


train_x = load_images("train-images-idx3-ubyte.gz")
train_y = load_labels("train-labels-idx1-ubyte.gz")
test_x = load_images("t10k-images-idx3-ubyte.gz")
test_y = load_labels("t10k-labels-idx1-ubyte.gz")

# ---------------------------------------------------------------------------
# Step 1: look at the data
# ---------------------------------------------------------------------------
print(train_x.shape, train_x.dtype, train_y.shape)   # [60000, 28, 28] uint8 [60000]
for row in train_x[0]:
    print("".join("#" if v > 128 else "." for v in row.tolist()))
print("label:", train_y[0].item())                   # 5

# ---------------------------------------------------------------------------
# Step 2: DataLoader
# ---------------------------------------------------------------------------
train_f = train_x.float() / 255
test_f = test_x.float() / 255
loader = DataLoader(TensorDataset(train_f, train_y), batch_size=64, shuffle=True)
xb, yb = next(iter(loader))      # 取出第一个 batch
print(xb.shape, yb.shape)        # [64, 28, 28] [64]
print(len(loader))               # 938 = 60000 / 64 向上取整

# ---------------------------------------------------------------------------
# Step 3: the model
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)     # (B, 28, 28) -> (B, 784)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = MLP()
print(sum(p.numel() for p in model.parameters()))    # 203530
print(F.cross_entropy(model(xb), yb).item())         # 约 2.30

# ---------------------------------------------------------------------------
# Step 5: test accuracy (defined before the loop, called after each epoch)
# ---------------------------------------------------------------------------
def accuracy(x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()

# ---------------------------------------------------------------------------
# Step 4: the training loop
# ---------------------------------------------------------------------------
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for epoch in range(8):
    for step, (xb, yb) in enumerate(loader):
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch == 0 and step % 200 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}")
    print(f"epoch {epoch}: train {accuracy(train_f, train_y):.4f}  test {accuracy(test_f, test_y):.4f}")
