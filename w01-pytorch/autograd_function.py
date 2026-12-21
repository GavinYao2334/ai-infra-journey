r"""W01 D4: plugging your own forward/backward into PyTorch.

Step 1: MySigmoid - the smallest custom autograd.Function
Step 2: LinearFn - derive the backward of y = x @ W.T + b, check it with gradcheck
Step 3: softmax + cross-entropy - derive dlogits = (softmax - onehot) / B
Step 4: leaf tensors, retain_grad, Tensor.register_hook
Step 5: nn.Module - parameters, buffers, state_dict, forward hooks

Rule: before every print, write your predicted output in a comment, then run and compare.

Run:  ..\.venv\Scripts\python.exe w01-pytorch\autograd_function.py   (from the ai-infra-journey folder)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# Step 1: MySigmoid - forward, ctx.save_for_backward, backward
# ---------------------------------------------------------------------------
class MySigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = 1 / (1 + torch.exp(-x))
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors          # 取出前向存的张量（是个元组）
        return grad_out * y * (1 - y)

x = torch.tensor([0.0, 2.0, -2.0], requires_grad=True)
y = MySigmoid.apply(x)
y.sum().backward()
print("ours :", x.grad, type(y.grad_fn).__name__)    # [0.25, 0.105, 0.105]  MySigmoidBackward

x2 = torch.tensor([0.0, 2.0, -2.0], requires_grad=True)
torch.sigmoid(x2).sum().backward()
print("torch:", x2.grad)                              # 一样
# ---------------------------------------------------------------------------
# Step 2: LinearFn + gradcheck
# ---------------------------------------------------------------------------
class LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b):
        ctx.save_for_backward(x, W)
        return x @ W.T + b

    @staticmethod
    def backward(ctx, dy):
        x, W = ctx.saved_tensors
        dx = dy @ W           # (B, out) @ (out, in) -> (B, in)
        dW = dy.T @ x         # (out, B) @ (B, in)   -> (out, in)
        db = dy.sum(dim=0)    # (out,)
        return dx, dW, db

x = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
W = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
b = torch.randn(4, dtype=torch.double, requires_grad=True)
print("gradcheck:", torch.autograd.gradcheck(LinearFn.apply, (x, W, b)))    # True
# ---------------------------------------------------------------------------
# Step 3: softmax + cross-entropy backward by hand
# ---------------------------------------------------------------------------
B, C = 4, 5
logits = torch.randn(B, C, dtype=torch.double, requires_grad=True)
target = torch.tensor([1, 0, 4, 2])
loss = F.cross_entropy(logits, target)
loss.backward()

p = torch.softmax(logits.detach(), dim=1)        # detach：只拿数值，不参与求导
onehot = F.one_hot(target, C).double()
manual = (p - onehot) / B
print("手推 == autograd:", torch.allclose(manual, logits.grad))   # True
print("每行之和:", manual.sum(dim=1))                               # 全是 0

big = torch.tensor([1000.0, 1001.0, 1002.0])
print(torch.exp(big) / torch.exp(big).sum())                        # [nan, nan, nan]
print(torch.exp(big - big.max()) / torch.exp(big - big.max()).sum())  # [0.0900, 0.2447, 0.6652]
# ---------------------------------------------------------------------------
# Step 4: leaf tensors, retain_grad, register_hook
# ---------------------------------------------------------------------------
a = torch.tensor([1.0, 2.0], requires_grad=True)
h = a * 3
out = (h ** 2).sum()
print(a.is_leaf, h.is_leaf, out.is_leaf)          # True False False

h.register_hook(lambda g: print("hook 看到 h 的梯度:", g))   # [6., 12.]   即 2h
out.backward()
print("a.grad:", a.grad)                          # [18., 36.]  即 2h × 3
print("h.grad:", h.grad)                          # None，还会给一条警告

a.grad = None
h = a * 3
h.retain_grad()
(h ** 2).sum().backward()
print("retain_grad 后 h.grad:", h.grad)           # [6., 12.]
# ---------------------------------------------------------------------------
# Step 5: nn.Module - parameters, buffers, state_dict, forward hook
# ---------------------------------------------------------------------------
class MyLinear(nn.Module):
    def __init__(self, nin, nout):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(nout, nin) * 0.1)
        self.bias = nn.Parameter(torch.zeros(nout))
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        self.calls += 1
        return LinearFn.apply(x, self.weight, self.bias)

m = MyLinear(3, 4)
print([(n, tuple(p.shape)) for n, p in m.named_parameters()])   # weight (4, 3), bias (4,)；没有 calls
print([(n, t.item()) for n, t in m.named_buffers()])            # calls 0

handle = m.register_forward_hook(lambda mod, inp, out: print("hook:", tuple(inp[0].shape), "->", tuple(out.shape)))
m(torch.randn(2, 3))                                            # hook: (2, 3) -> (2, 4)
handle.remove()

print(list(m.state_dict().keys()))                              # ['weight', 'bias', 'calls']

ref = nn.Linear(3, 4)
ref.load_state_dict({"weight": m.weight.detach(), "bias": m.bias.detach()})
xx = torch.randn(2, 3)
print("和 nn.Linear 一致:", torch.allclose(m(xx), ref(xx)))      # True