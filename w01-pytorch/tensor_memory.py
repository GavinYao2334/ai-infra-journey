r"""W01 D2: tensor memory model - broadcasting, as_strided, in-place ops.

Rule: before every print, write your predicted output in a comment, then run and compare.

Run:  ..\.venv\Scripts\python.exe w01-pytorch\tensor_memory.py   (from the ai-infra-journey folder)
"""
import torch

# ---------------------------------------------------------------------------
# B1: broadcasting - result shapes, and why expand costs no memory
# ---------------------------------------------------------------------------
pairs = [((3, 1), (1, 4)), ((2, 3), (3,)), ((4, 1, 3), (2, 1)), ((5,), ()), ((2, 3), (2,))]
for s1, s2 in pairs:
    try:
        r = torch.zeros(s1) + torch.zeros(s2)
        print(f"{str(s1):10s} + {str(s2):7s} -> {tuple(r.shape)}")
    except RuntimeError:
        print(f"{str(s1):10s} + {str(s2):7s} -> 报错")
row = torch.arange(4)
e = row.expand(3, 4)
print("expand(3,4) stride:", e.stride(), " 和 row 共享内存:",
      e.untyped_storage().data_ptr() == row.untyped_storage().data_ptr())

# ---------------------------------------------------------------------------
# B2: as_strided - build transpose, sliding windows and x[1:, 1:] by hand
# ---------------------------------------------------------------------------
x = torch.arange(6).reshape(2, 3)
my_t = torch.as_strided(x, size=(3, 2), stride=(1, 3))
print("手写转置 == x.T:", torch.equal(my_t, x.T))

s = torch.arange(8)
win = torch.as_strided(s, size=(6, 3), stride=(1, 1))
print("滑动窗口:\n", win)
print("== unfold:", torch.equal(win, s.unfold(0, 3, 1)))

x = torch.arange(12).reshape(3, 4)
sub = x[1:, 1:]
print("x[1:,1:] stride:", sub.stride(), " storage_offset:", sub.storage_offset(),
      " == as_strided:", torch.equal(sub, torch.as_strided(x, (2, 3), (4, 1), 5)))

# ---------------------------------------------------------------------------
# B3: in-place ops and the version counter - why backward fails
# ---------------------------------------------------------------------------
a = torch.randn(3, requires_grad=True)
b = a.sigmoid()
print("b._version 改之前:", b._version)
b.mul_(2)
print("b._version 改之后:", b._version)
try:
    b.sum().backward()
except RuntimeError as err:
    print("backward 报错:", str(err)[:90], "...")

a = torch.randn(3, requires_grad=True)
b = a.sigmoid()
b = b * 2          # 非原地：生成新张量，原来的 sigmoid 输出没被改
b.sum().backward()
print("改成非原地后 backward 成功, a.grad =", a.grad)