"""
learn_mup_muon.py —— 理解 muP(超参迁移) 与 Muon(优化器)

两个都是"scaling/优化器"方向的高频词：
- muP(Maximal Update Parameterization)：让小模型调好的超参(尤其学习率)能【直接迁移】到大模型，
  不用在大模型上重调 → 省海量算力。核心：按宽度(width)正确缩放 init 和 lr，使训练动态与宽度无关。
- Muon：一种新优化器，对 2D 权重矩阵的更新做【正交化】，让各方向更新更均匀，常比 Adam 更快更稳。

对照周报：muP / Tensor Programs V(Yang 2022)；Muon(Keller Jordan 2024)。
运行：python learn_mup_muon.py
"""

import torch

torch.manual_seed(0)

print("=" * 64)
print("第一部分：muP —— 为什么最优学习率会随宽度漂移，怎么修")
print("=" * 64)
print("""设一层权重 W(width×width)，输入 x(各元素~O(1))。做一步梯度更新后，
输出的变化量 Δy ≈ lr × ||x||² × (梯度方向) ，而 ||x||² ≈ width。
→ 固定 lr 时(标准参数化 SP)：Δy 随 width 线性放大 → 宽模型"步子"过大 → 最优 lr 随宽度变。
→ muP：让 lr ∝ 1/width → Δy 与 width 无关 → 最优 lr 不漂移、可迁移。\n""")

def one_step_output_change(width, lr):
    # 模拟一步更新对输出的影响量级；用【每坐标 RMS】度量(除以 sqrt(width) 去掉维度数的影响)
    x = torch.randn(width)                    # 输入，元素 ~O(1)
    dy = torch.randn(width)                   # 来自上游的梯度信号(单位尺度)
    grad = torch.outer(dy, x)                 # dL/dW = outer(dy, x)
    delta_y = lr * (grad @ x)                 # Δy = -lr * grad @ x (符号忽略)
    return delta_y.norm().item() / (width ** 0.5)   # 每坐标 RMS 变化量

print(f"{'width':>8}{'SP(固定lr=0.1)':>22}{'muP(lr=0.1/width)':>24}")
for width in [64, 256, 1024, 4096]:
    sp = one_step_output_change(width, lr=0.1)
    mup = one_step_output_change(width, lr=0.1 / width)
    print(f"{width:>8}{sp:>22.3f}{mup:>24.4f}")
print("""→ (每坐标 RMS 变化量) SP 那列随 width 线性暴涨(步子越来越大，大模型得重调小 lr)；
   muP 那列基本恒定(≈0.1) → 小模型上调好的 lr 能直接用到大模型(超参迁移)。""")
print("\n" + "=" * 64)
print("第二部分：Muon —— 把更新矩阵'正交化'，让各方向步子均匀")
print("=" * 64)
print("""普通优化器(SGD/Adam)直接拿梯度(或其变体)当更新，梯度矩阵的不同'方向'(奇异值)
量级悬殊——强方向走太快、弱方向几乎不动。
Muon：对 2D 权重的更新矩阵做【正交化】(用 Newton-Schulz 迭代近似)，让所有奇异值≈1，
即各方向步长均匀 → 更充分地利用每个方向，常比 Adam 更快更稳。\n""")

def newton_schulz(G, steps=5):
    # Keller Jordan 的 Muon 五次迭代，近似把 G 正交化(奇异值拉到≈1)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    transpose = G.size(0) > G.size(1)
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X

G = torch.randn(6, 6)                          # 假设这是动量梯度矩阵
sv_before = torch.linalg.svdvals(G)            # 原始奇异值(悬殊)
U = newton_schulz(G)                           # Muon 的正交化更新
sv_after = torch.linalg.svdvals(U)             # 正交化后奇异值(≈1)
print("原始梯度 G 的奇异值：   ", [round(v, 2) for v in sv_before.tolist()])
print("Muon 正交化后的奇异值：", [round(v, 2) for v in sv_after.tolist()])
print(f"原始: 最大/最小 = {sv_before.max()/sv_before.min():.1f} 倍 (很悬殊)")
print(f"Muon: 最大/最小 = {sv_after.max()/sv_after.min():.2f} 倍 (≈1，均匀)")
print("""→ Muon 把更新矩阵的奇异值从'悬殊'拉到'几乎全为1'，等价于沿所有正交方向
   迈等长的步子，不会被少数强方向主导。实践中它对 2D 权重(线性层/注意力矩阵)
   收敛更快；1D 参数(bias/norm)仍用 Adam。""")

print("\n" + "=" * 64)
print("一句话串联")
print("=" * 64)
print("""muP 解决'大模型超参不用重调'(按宽度缩放 init/lr，让训练动态与宽度无关)；
Muon 解决'更新方向不均衡'(正交化更新，各方向步子均匀)。两者都服务于
'更低成本、更稳地把模型训大'——正是你们 scaling 方向的核心工具。""")
