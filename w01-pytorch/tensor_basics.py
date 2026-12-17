r"""W01 D1: tensor basics.

Rule: before every print, write your predicted output in a comment, then run and compare.
Wrong predictions are what you learn today; copy them into notes/w01-d1.md.

Run:  ..\.venv\Scripts\python.exe w01-pytorch\tensor_basics.py   (from the ai-infra-journey folder)
"""
import numpy as np
import torch

def show(name, t):
    print(f"{name}: {t}, shape: {t.shape}, dtype: {t.dtype}, device: {t.device}, stride: {t.stride()}, is_contiguous: {t.is_contiguous()}")

def same_memory(t1, t2):
    return t1.untyped_storage().data_ptr() == t2.untyped_storage().data_ptr()
# ---------------------------------------------------------------------------
# Exercise 1: creating tensors
# ---------------------------------------------------------------------------
print("Exercise 1: creating tensors")
print(torch.tensor([[1, 2], [3, 4]]))  # 2x2 tensor with integers
print(torch.zeros((2, 3)))  # 2x3 tensor filled with zeros
print(torch.full((3, 2), 7.0))  # 3x2 tensor filled with 7.0
print(torch.arange(0, 10, 2))  # 1D tensor with values [0, 2, 4, 6, 8]
print(torch.linspace(0, 1, 5))  # 1D tensor with 5 values evenly spaced between 0 and 1
print(torch.eye(3))  # 3x3 identity matrix

#随机种子：同一个种子，结果能复现
torch.manual_seed(42)
r1 = torch.randn(3)
r2 = torch.randn(3)

torch.manual_seed(42)
r3 = torch.randn(3)
print("r1 == r2:",torch.equal(r1, r2), "r1 == r3:", torch.equal(r1, r3))  # False

#from_numpy 共享内存，torch.tensor 复制
a = np.zeros(3)
t_shared = torch.from_numpy(a)
t_copy = torch.tensor(a)
a[0] = 5

print("t_shared:", t_shared,"t_copy:", t_copy)  # tensor([5., 0., 0.], dtype=torch.float64)
print("empty:", torch.empty(3))  

# ---------------------------------------------------------------------------
# Exercise 2: tensor attributes (shape, dtype, device, stride, contiguity)
# ---------------------------------------------------------------------------
print("\n=== 练习 2 ===")
# 预测每一行的 stride 和 contiguous：
show("1D (3,)", torch.arange(3))                    # 预测：stride=____ contiguous=____
x = torch.arange(6).reshape(2, 3)
show("x (2,3)", x)                                  # 预测：stride=____
show("x3 (2,3,4)", torch.arange(24).reshape(2, 3, 4))  # 预测：stride=____
show("x.T", x.T)                                    # 预测：stride=____ contiguous=____
show("x[:, 1]", x[:, 1])                            # 预测：stride=____
show("x[::2]", x[::2])                              # 预测：stride=____
show("x[None]", x[None])                            # 预测：shape=____

# 最后一维 stride 是 1，但不连续的例子
y = torch.arange(12).reshape(3, 4)[:, :2]
show("y=[:, :2]", y)                                # 预测：stride=____ contiguous=____

# contiguous() 会怎么做？
xt_c = x.T.contiguous()
show("x.T.contig", xt_c)                            # 预测：stride=____
# 预测：和 x 共享内存吗？____
print("x.T.contiguous() 和 x 共享内存:", same_memory(xt_c, x))

# view 要求内存排布合适，不连续的转置拉不平
# 预测：x.T.view(-1) 能成功吗？____  reshape(-1) 呢？____
try:
    x.T.view(-1)
    print("x.T.view(-1) 成功")
except RuntimeError as e:
    print("x.T.view(-1) 报错:", str(e)[:60], "...")
print("x.T.reshape(-1):", x.T.reshape(-1))

# ---------------------------------------------------------------------------
# Exercise 3: indexing and slicing - which results share memory with x?
# ---------------------------------------------------------------------------
print("\n=== 练习 3 ===")
x = torch.arange(12).reshape(3, 4)
cases = {
    # 基本索引
    "x[1]": x[1],
    "x[1, 2]": x[1, 2],
    "x[:, 1]": x[:, 1],
    "x[1:3]": x[1:3],
    "x[::2]": x[::2],
    "x[..., -1]": x[..., -1],
    "x[None]": x[None],
    # 高级索引
    "x[[0, 2]]": x[[0, 2]],
    "x[x > 5]": x[x > 5],
    "x[[0,2],[1,3]]": x[[0, 2], [1, 3]],
    "x[1:, [0, 2]]": x[1:, [0, 2]],
}
# 预测：哪些是 True（视图），哪些是 False（副本）？____
for name, t in cases.items():
    print(f"{name:16s} 共享内存: {same_memory(t, x)}")

# 用「改一个元素」再验证一次
x = torch.arange(6).reshape(2, 3)
v = x[:, 1]
v[0] = 100
# 预测：x 变了吗？____
print("改视图之后 x =", x.tolist())

x = torch.arange(6).reshape(2, 3)
c = x[[0, 1]]
c[0, 0] = 100
# 预测：x 变了吗？____
print("改副本之后 x =", x.tolist())

# 高级索引出现在赋值号左边：直接写进原张量
x = torch.arange(6).reshape(2, 3)
x[[0, 1], 0] = 100
# 预测：x 变了吗？____
print("x[[0,1], 0] = 100 之后 x =", x.tolist())

# ---------------------------------------------------------------------------
# Exercise 4: dtypes and precision
# ---------------------------------------------------------------------------
for dt in (torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(dt)
    print(f"{str(dt):15s} max={f.max:.4g}  eps={f.eps:.4g}  1/3 存成它={torch.tensor(1/3, dtype=dt).item():.10f}")
print("70000 -> fp16:", torch.tensor(70000.0, dtype=torch.float16).item(),
      " bf16:", torch.tensor(70000.0, dtype=torch.bfloat16).item())
print("int + 0.5 :", (torch.tensor([1, 2]) + 0.5).dtype)
print("int / 2   :", torch.tensor([3]) / 2, (torch.tensor([3]) / 2).dtype)
print("int // 2  :", torch.tensor([3]) // 2, (torch.tensor([3]) // 2).dtype)

# ---------------------------------------------------------------------------
# Exercise 5: einsum
# ---------------------------------------------------------------------------
torch.manual_seed(0)
A = torch.randn(2, 3); B = torch.randn(3, 4)
bA = torch.randn(5, 2, 3); bB = torch.randn(5, 3, 4)
u = torch.randn(3); v = torch.randn(4)
S = torch.randn(3, 3)
q = torch.randn(2, 4, 6, 8); k = torch.randn(2, 4, 6, 8)
checks = {
    "matmul    ij,jk->ik": (torch.einsum("ij,jk->ik", A, B), A @ B),
    "bmm       bij,bjk->bik": (torch.einsum("bij,bjk->bik", bA, bB), torch.bmm(bA, bB)),
    "outer     i,j->ij": (torch.einsum("i,j->ij", u, v), torch.outer(u, v)),
    "row sum   ij->i": (torch.einsum("ij->i", A), A.sum(dim=1)),
    "trace     ii->": (torch.einsum("ii->", S), torch.trace(S)),
    "transpose ij->ji": (torch.einsum("ij->ji", A), A.T),
    "attention bhqd,bhkd->bhqk": (torch.einsum("bhqd,bhkd->bhqk", q, k), q @ k.transpose(-2, -1)),
}
for name, (got, ref) in checks.items():
    print(f"{name:28s} shape={tuple(got.shape)}  一致={torch.allclose(got, ref, atol=1e-6)}")