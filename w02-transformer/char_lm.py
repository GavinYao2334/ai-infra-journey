r"""W02 D2 (part 1): a character-level language model, without and with attention.

Step 1: turn text into training data (the text provides its own answers)
Step 2: Bigram - guess the next character from the current one only
Step 3: position embedding - attention alone cannot tell the order
Step 4: OneHeadLM - add one attention head and train again

Data: ../data/shakespeare/input.txt (next to this repo, not committed).
Run:  ..\.venv\Scripts\python.exe w02-transformer\char_lm.py   (from the ai-infra-journey folder)
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
DATA = Path(__file__).resolve().parents[2] / "data" / "shakespeare" / "input.txt"

T = 32              # how many characters the model sees at once
B = 32              # sequences per batch
C = 64              # length of each character's vector


# ------------------- given: your attention layer from W02 D1 -------------------
def attention(q, k, v):
    t, d = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    mask = torch.tril(torch.ones(t, t))
    scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):
        out, _ = attention(self.query(x), self.key(x), self.value(x))
        return out


# --------------- given: the same five-step loop as MNIST, with AdamW ---------------
def lm_loss(model, x, y):
    logits = model(x)                                              # (B, T, vocab)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def train(model, steps=3000, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        x, y = get_batch(train_data)                               # you write get_batch in step 1
        loss = lm_loss(model, x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"  step {step:4d}  loss {loss.item():.3f}")
    with torch.no_grad():                                          # average over 100 unseen batches
        val = sum(lm_loss(model, *get_batch(val_data)).item() for _ in range(100)) / 100
    print(f"  validation loss {val:.3f}")


# ---------------------------------------------------------------------------
# Step 1: turn text into training data
# ---------------------------------------------------------------------------
text = DATA.read_text(encoding="utf-8")
chars = sorted(set(text))                             # 所有不同的字符
vocab = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}          # 字符 → 编号
encode = lambda s: [stoi[ch] for ch in s]
decode = lambda ids: "".join(chars[i] for i in ids)   # 编号 → 字符
print("总字数:", len(text), " 不同字符:", vocab)

data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(data):
    starts = torch.randint(len(data) - T, (B,)).tolist()          # 32 个随机起点
    x = torch.stack([data[i:i + T] for i in starts])
    y = torch.stack([data[i + 1:i + T + 1] for i in starts])      # 往后挪一位
    return x, y

x, y = get_batch(train_data)
print(x.shape, y.shape)                               # [32, 32] [32, 32]
print("x:", repr(decode(x[0].tolist())))
print("y:", repr(decode(y[0].tolist())))

# ---------------------------------------------------------------------------
# Step 2: Bigram - no attention
# ---------------------------------------------------------------------------
class Bigram(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab, C)
        self.out = nn.Linear(C, vocab)

    def forward(self, idx):                # idx: (B, T) 的编号
        return self.out(self.tok(idx))     # (B, T) → (B, T, C) → (B, T, vocab)

@torch.no_grad()
def generate(model, n):
    idx = torch.zeros(1, 1, dtype=torch.long)                  # 从编号 0（换行）开始
    for _ in range(n):
        logits = model(idx[:, -T:])[:, -1]                     # 最多看最近 T 个字，只要最后一个字的分数
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)      # 按概率抽一个
        idx = torch.cat([idx, next_id], dim=1)                 # 接到后面
    return decode(idx[0].tolist())

print("瞎猜的 loss:", math.log(vocab))
bigram = Bigram()
print("Bigram:")
train(bigram)
print(generate(bigram, 200))

# ---------------------------------------------------------------------------
# Step 3: position embedding
# ---------------------------------------------------------------------------
tok, pos, head = nn.Embedding(vocab, C), nn.Embedding(T, C), Head(C, C)
a = torch.tensor([[1, 2, 3]])
b = torch.tensor([[2, 1, 3]])            # 前两个字对调
p = pos(torch.arange(3))                 # 第 0、1、2 个位置的向量，(3, C)

print("没有位置，最后一个字的输出相同:", torch.allclose(head(tok(a))[:, -1], head(tok(b))[:, -1], atol=1e-6))
print("加上位置，最后一个字的输出相同:", torch.allclose(head(tok(a) + p)[:, -1], head(tok(b) + p)[:, -1], atol=1e-6))

# ---------------------------------------------------------------------------
# Step 4: OneHeadLM - with attention
# ---------------------------------------------------------------------------
class OneHeadLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab, C)
        self.pos = nn.Embedding(T, C)
        self.head = Head(C, C)
        self.out = nn.Linear(C, vocab)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t))      # 是什么字 + 第几个
        x = self.head(x)                                   # 从前面的字取信息
        return self.out(x)

one_head = OneHeadLM()
print("OneHeadLM:")
train(one_head)
print(generate(one_head, 200))