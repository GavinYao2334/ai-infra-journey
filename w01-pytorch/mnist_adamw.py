r"""W01 D5 (part 2): AdamW, learning-rate schedule, checkpoint.

Step 1: MyAdamW - write the optimizer by hand, compare with torch.optim.AdamW
Step 2: SGD vs AdamW on MNIST
Step 3: learning-rate schedule - warmup + cosine
Step 4: checkpoint - save, resume, and get exactly the same result

Run:  ..\.venv\Scripts\python.exe w01-pytorch\mnist_adamw.py   (from the ai-infra-journey folder)
"""
import gzip
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DATA = Path(__file__).resolve().parents[2] / "data" / "mnist"
CKPT = Path(__file__).with_name("mnist_ckpt.pt")      # *.pt is ignored by git


# --------------------------- given: same as part 1 ---------------------------
def load(name, offset):
    with gzip.open(DATA / name, "rb") as f:
        return torch.from_numpy(np.frombuffer(f.read(), dtype=np.uint8, offset=offset).copy())


train_f = load("train-images-idx3-ubyte.gz", 16).reshape(-1, 784).float() / 255
train_y = load("train-labels-idx1-ubyte.gz", 8).long()
test_f = load("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784).float() / 255
test_y = load("t10k-labels-idx1-ubyte.gz", 8).long()


def make_model():
    torch.manual_seed(0)          # every call starts from the same random parameters
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))


def make_loader(epoch):
    g = torch.Generator().manual_seed(epoch)          # shuffle order depends only on the epoch
    return DataLoader(TensorDataset(train_f, train_y), batch_size=64, shuffle=True, generator=g)


def accuracy(model):
    with torch.no_grad():
        return (model(test_f).argmax(dim=1) == test_y).float().mean().item()


def train_epoch(model, opt, epoch, sched=None):
    for xb, yb in make_loader(epoch):
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()          # update the learning rate after every step


def max_diff(a, b):
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))


# ---------------------------------------------------------------------------
# Step 1: MyAdamW
# ---------------------------------------------------------------------------
class MyAdamW:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
        self.params = list(params)
        self.lr, self.beta1, self.beta2, self.eps, self.wd = lr, beta1, beta2, eps, wd
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)         # m = β1·m + (1−β1)·g
            v.mul_(self.beta2).add_(g * g, alpha=1 - self.beta2)     # v = β2·v + (1−β2)·g²
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            p.mul_(1 - self.lr * self.wd)                            # 权重衰减
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

ours, ref = make_model(), make_model()
opt_ours = MyAdamW(ours.parameters())
opt_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3, weight_decay=0.01)
for step, (xb, yb) in enumerate(make_loader(0)):
    if step == 20:
        break
    for model, opt in ((ours, opt_ours), (ref, opt_ref)):
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
print("和官方 AdamW 最大差:", max_diff(ours, ref))      # 约 2e-8，浮点误差

# ---------------------------------------------------------------------------
# Step 2: SGD vs AdamW
# ---------------------------------------------------------------------------
for cls, lr in ((torch.optim.SGD, 0.1), (torch.optim.SGD, 0.001),
                (torch.optim.AdamW, 0.001), (torch.optim.AdamW, 0.1)):
    model = make_model()
    opt = cls(model.parameters(), lr=lr)
    for epoch in range(3):
        train_epoch(model, opt, epoch)
    print(f"{cls.__name__:6s} lr={lr:<6} test {accuracy(model):.4f}")

# ---------------------------------------------------------------------------
# Step 3: warmup + cosine
# ---------------------------------------------------------------------------
TOTAL, WARMUP = 938 * 3, 200

def lr_factor(step):
    if step < WARMUP:
        return (step + 1) / WARMUP
    progress = (step - WARMUP) / (TOTAL - WARMUP)
    return 0.5 * (1 + math.cos(math.pi * progress))

print([round(lr_factor(s), 4) for s in (0, 199, 1507, 2813)])    # [0.005, 1.0, 0.5, 0.0]

for use_sched in (False, True):
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor) if use_sched else None
    for epoch in range(3):
        train_epoch(model, opt, epoch, sched)
    print("调度" if use_sched else "固定", f"test {accuracy(model):.4f}")

# ---------------------------------------------------------------------------
# Step 4: checkpoint
# ---------------------------------------------------------------------------
full = make_model()
opt = torch.optim.AdamW(full.parameters(), lr=1e-3)
train_epoch(full, opt, 0)
torch.save({"model": full.state_dict(), "opt": opt.state_dict(), "next_epoch": 1}, CKPT)
train_epoch(full, opt, 1)

def resume(with_opt):
    ckpt = torch.load(CKPT)
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.load_state_dict(ckpt["model"])
    if with_opt:
        opt.load_state_dict(ckpt["opt"])
    train_epoch(model, opt, ckpt["next_epoch"])
    return model

print("完整恢复，差:", max_diff(full, resume(True)))         # 0.0，一模一样
print("漏掉优化器，差:", max_diff(full, resume(False)))      # 约 0.15
print("文件大小:", CKPT.stat().st_size / 1e6, "MB")          # 约 2.4 MB