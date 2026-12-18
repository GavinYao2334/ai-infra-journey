r"""W01 D3: micrograd - a tiny autograd engine, written from scratch.

Part 1 (today): numerical derivative, the Value class, manual and automatic backward.
Part 2 (next time): Neuron / Layer / MLP, training loop, check against PyTorch.

Rule: before every print, write your predicted output in a comment, then run and compare.

Run:  ..\.venv\Scripts\python.exe w01-pytorch\micrograd.py   (from the ai-infra-journey folder)
"""
import math

# ---------------------------------------------------------------------------
# Step 1: numerical derivative - nudge x by a tiny h and watch f(x) move
# ---------------------------------------------------------------------------
def f(x):
    return 3*x**2 - 4*x + 5

h = 1e-6
for x in (3.0,-1.0,2/3):
    print(f"x = {x:.4f}  导数 ≈ {(f(x + h) - f(x))/ h:.4f}")

# ---------------------------------------------------------------------------
# Step 2: the Value class - forward pass that remembers how it was computed
# ---------------------------------------------------------------------------
class Value:
    def __init__(self, data, _children = (), _op = "", label=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda : None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value({self.label}: data = {self.data:.4f}, grad = {self.grad:.4f})"

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), "*")


a = Value(2.0, label="a"); b=Value(-3.0,label="b"); c=Value(10.0,label = "c")

e = a*b; e.label = "e"
d = e+c; d.label = "d"
f = Value(-2.0, label = "f")
L =d*f; L.label = "L"
print(L,L._op,sorted(p.label for p in L._prev))


# ---------------------------------------------------------------------------
# Step 3: backward by hand - chain rule on the L = (a*b + c) * f graph
# ---------------------------------------------------------------------------

# 节点	梯度
# L	1
# d	f = −2
# f	d = 4
# c	d 的梯度 × 1 = −2
# e	d 的梯度 × 1 = −2
# a	e 的梯度 × b = (−2) × (−3) = 6
# b	e 的梯度 × a = (−2) × 2 = −4

h = 1e-6
def L_of(a_val):
    return ((a_val * -3.0) + 10.0) * -2.0
print("数值 dL/da:", (L_of(2.0 + h) - L_of(2.0)) / h)    # ≈ 6
# ---------------------------------------------------------------------------
# Step 4: automatic backward - _backward closures, tanh, topological sort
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
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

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


# 第 2 步的式子
a = Value(2.0, label="a"); b = Value(-3.0, label="b"); c = Value(10.0, label="c")
e = a * b; e.label = "e"
d = e + c; d.label = "d"
f = Value(-2.0, label="f")
L = d * f; L.label = "L"
L.backward()
for v in (a, b, c, e, d, f, L):
    print(v)

# 一个神经元
x1 = Value(2.0, label="x1"); x2 = Value(0.0, label="x2")
w1 = Value(-3.0, label="w1"); w2 = Value(1.0, label="w2")
bias = Value(6.8813735870195432, label="b")
n = x1 * w1 + x2 * w2 + bias; n.label = "n"
o = n.tanh(); o.label = "o"
o.backward()
for v in (o, n, x1, w1, x2, w2, bias):
    print(v)
# ---------------------------------------------------------------------------
# Step 5: the reuse bug - why gradients must be accumulated with +=
# ---------------------------------------------------------------------------
# 用 += 得 2.0，正确；改成 = 得 1.0，错了：两次 self.grad = ...、other.grad = ... 写的是同一个 a，
# 后一次把前一次覆盖了。

# 和 PyTorch 的联系： PyTorch 的 .grad 也是累加的。所以训练循环里每一步都要先 optimizer.zero_grad() 清零，
# 否则这一步的梯度会叠加到上一步上。这个设计也有好处：显存不够时，可以跑几个小 batch、让梯度自动累加起来，
# 再更新一次参数，这叫梯度累积（gradient accumulation）。