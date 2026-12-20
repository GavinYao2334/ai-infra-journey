r"""W01 D3 part 2: micrograd - neural network on top of the Value engine.

Step 6: a more complete Value (works with plain numbers, -, **)
Step 7: Neuron / Layer / MLP
Step 8: training loop (forward -> loss -> zero grad -> backward -> update)
Step 9: same network in PyTorch - gradients must match

Rule: before every print, write your predicted output in a comment, then run and compare.

Run:  ..\.venv\Scripts\python.exe w01-pytorch\micrograd_mlp.py   (from the ai-infra-journey folder)
"""
import math
import random

import torch

# ---------------------------------------------------------------------------
# Step 6: a more complete Value - copy the Step 4 class from micrograd.py, then extend it
# ---------------------------------------------------------------------------
class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value({self.label}: data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "只支持数字次方"
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):            # -a
        return self * -1

    def __sub__(self, other):     # a - b
        return self + (-other)

    def __radd__(self, other):    # 2 + a
        return self + other

    def __rmul__(self, other):    # 2 * a
        return self * other

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


a = Value(3.0)
print((2 + a).data, (2 * a).data, (a - 1).data, (-a).data, (a ** 2).data)   # 5 6 2 -3 9
y = a ** 2
y.backward()
print("d(a²)/da =", a.grad)    # 6

# ---------------------------------------------------------------------------
# Step 7: Neuron / Layer / MLP
# ---------------------------------------------------------------------------
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs    # 只有一个输出时直接返回它，方便用

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts                          # [3, 4, 4, 1]
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)                               # 上一层的输出 = 下一层的输入
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


random.seed(42)
model = MLP(3, [4, 4, 1])
print("参数个数:", len(model.parameters()))      # 4×(3+1) + 4×(4+1) + 1×(4+1) = 16 + 20 + 5 = 41
print(model([2.0, 3.0, -1.0]))

# ---------------------------------------------------------------------------
# Step 9: before training - the same network in PyTorch, gradients must match
# ---------------------------------------------------------------------------
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

# micrograd 这边
ypred = [model(x) for x in xs]
loss = sum((yp - yt) ** 2 for yp, yt in zip(ypred, ys))
for p in model.parameters():
    p.grad = 0.0
loss.backward()

# PyTorch 这边：复制同样的初始参数
Ws, Bs = [], []
for layer in model.layers:
    Ws.append(torch.tensor([[w.data for w in n.w] for n in layer.neurons], dtype=torch.double, requires_grad=True))
    Bs.append(torch.tensor([n.b.data for n in layer.neurons], dtype=torch.double, requires_grad=True))
X = torch.tensor(xs, dtype=torch.double)
Y = torch.tensor(ys, dtype=torch.double)
h = X
for W, B in zip(Ws, Bs):
    h = torch.tanh(h @ W.T + B)
tloss = ((h.squeeze(1) - Y) ** 2).sum()     # h 是 (4, 1)，squeeze(1) 去掉长度为 1 的那一维变成 (4,)
tloss.backward()

print("loss  micrograd:", loss.data, " torch:", tloss.item())
ours = torch.tensor([p.grad for p in model.parameters()], dtype=torch.double)
theirs = torch.cat([torch.cat([W.grad, B.grad[:, None]], dim=1).reshape(-1) for W, B in zip(Ws, Bs)])
print("最大梯度差:", (ours - theirs).abs().max().item())
# ---------------------------------------------------------------------------
# Step 8: training loop
# ---------------------------------------------------------------------------
# micrograd 这边
lr = 0.05
for k in range(30):
    ypred = [model(x) for x in xs]                                 # 1. 前向
    loss = sum((yp - yt) ** 2 for yp, yt in zip(ypred, ys))        # 2. loss
    for p in model.parameters():                                   # 3. 清零
        p.grad = 0.0
    loss.backward()                                                # 4. 反向
    for p in model.parameters():                                   # 5. 更新
        p.data -= lr * p.grad
    if k % 5 == 0 or k == 29:
        print(f"iter {k:2d}  loss = {loss.data:.4f}")
print("预测:", [round(model(x).data, 3) for x in xs], " 目标:", ys)
