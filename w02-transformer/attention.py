r"""W02 D1: self-attention from scratch.

Step 1: causal mask - every token may only look at itself and earlier tokens
Step 2: Q, K, V - compute attention for a 3-word sentence
Step 3: why divide by sqrt(d)
Step 4: Head - a trainable attention layer, checked against PyTorch

Run:  ..\.venv\Scripts\python.exe w02-transformer\attention.py   (from the ai-infra-journey folder)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# ---------------------------------------------------------------------------
# Step 1: causal mask
# ---------------------------------------------------------------------------
T = 3
mask = torch.tril(torch.ones(T, T))
scores = torch.zeros(T, T).masked_fill(mask == 0, float("-inf"))
print(scores)
print(torch.softmax(scores, dim=-1))
# [[1.000, 0.000, 0.000],
#  [0.500, 0.500, 0.000],
#  [0.333, 0.333, 0.333]]

# ---------------------------------------------------------------------------
# Step 2: Q, K, V
# ---------------------------------------------------------------------------
q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])     # 我、爱、猫
k = torch.tensor([[1., 2.], [0., 1.], [3., 0.]])
v = torch.tensor([[10., 0.], [0., 10.], [5., 5.]])

def attention(q, k, v):
    T, d = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    mask = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights

print(q @ k.T)            # [[1, 0, 3], [2, 1, 0], [3, 1, 3]]
out, weights = attention(q, k, v)
print(weights)
# [[1.000, 0.000, 0.000],
#  [0.670, 0.330, 0.000],
#  [0.446, 0.108, 0.446]]
print(out)
# [[10.000, 0.000],
#  [ 6.698, 3.302],
#  [ 6.687, 3.313]]

# ---------------------------------------------------------------------------
# Step 3: why divide by sqrt(d)
# ---------------------------------------------------------------------------

d = 512
q1, k8 = torch.randn(1000, 1, d), torch.randn(1000, 8, d)      # 重复 1000 组，取平均更可靠
s = q1 @ k8.transpose(-2, -1)
print("分数的标准差:", s.std().item(), " √d =", math.sqrt(d))
print("不除，最大比例的平均:", torch.softmax(s, dim=-1).amax(dim=-1).mean().item())
print("除以 √d:           ", torch.softmax(s / math.sqrt(d), dim=-1).amax(dim=-1).mean().item())

# ---------------------------------------------------------------------------
# Step 4: Head
# ---------------------------------------------------------------------------
class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):
        return attention(self.query(x), self.key(x), self.value(x))

head = Head(32, 16)
x = torch.randn(2, 5, 32)
out, weights = head(x)
print(out.shape, weights.shape)                  # [2, 5, 16] [2, 5, 5]
print("每行和为 1:", torch.allclose(weights.sum(dim=-1), torch.ones(2, 5)))
print("没看后面的词:", (weights.triu(diagonal=1) == 0).all().item())

ref = F.scaled_dot_product_attention(head.query(x), head.key(x), head.value(x), is_causal=True)
print("和 PyTorch 一致:", torch.allclose(out, ref, atol=1e-6))

x2 = x.clone()
x2[:, -1] = torch.randn(2, 32)                   # 只换掉最后一个词
out2, _ = head(x2)
print("前 4 个词不变:", torch.allclose(out[:, :4], out2[:, :4]))
print("最后一个词变了:", not torch.allclose(out[:, 4], out2[:, 4]))