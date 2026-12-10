"""
learn_svd.py —— 理解奇异值(singular values)与 SVD

一句话：任意矩阵都是一个"线性变换"，奇异值就是它在各个主方向上的【拉伸倍数】。
几何直觉：矩阵把"单位圆"变成"椭圆"，椭圆各半轴的长度 = 奇异值。

串联你学过的：
  - Muon：把梯度矩阵正交化 = 把所有奇异值拉成 ≈1。
  - MLA：K/V 低秩压缩 = 只保留最大的几个奇异值(丢掉小的冗余)。
运行：python learn_svd.py
"""

import torch
import math

torch.manual_seed(0)

print("=" * 60)
print("例1：最简单——对角矩阵的奇异值就是对角元绝对值")
print("=" * 60)
G = torch.diag(torch.tensor([3.0, 2.0, 0.5]))
print("G =\n", G)
print("奇异值 =", [round(v, 3) for v in torch.linalg.svdvals(G).tolist()])
print("→ 对角阵最直观：3、2、0.5 就是三个方向各自的拉伸倍数\n")

print("=" * 60)
print("例2：几何直觉——矩阵把'单位圆'拉成'椭圆'，半轴长=奇异值")
print("=" * 60)
A = torch.tensor([[2.0, 1.0],
                  [0.0, 1.5]])
# 在单位圆上取很多点，经过 A 变换，看变换后向量的最长/最短长度
theta = torch.linspace(0, 2 * math.pi, 2000)
circle = torch.stack([theta.cos(), theta.sin()])      # (2, N) 单位圆
ellipse = A @ circle                                   # (2, N) 变换后=椭圆
lengths = ellipse.norm(dim=0)                          # 每个点到原点的距离
sv = torch.linalg.svdvals(A)
print("矩阵 A =\n", A)
print(f"变换后向量的最长 = {lengths.max():.4f}, 最短 = {lengths.min():.4f}")
print(f"A 的奇异值       = {[round(v,4) for v in sv.tolist()]}")
print("→ 椭圆最长半轴 = 最大奇异值, 最短半轴 = 最小奇异值, 完全吻合")
print("  即：奇异值 = 这个变换在各主方向上能把向量拉多长\n")
print("=" * 60)
print("例3：SVD 分解 G = U·Σ·Vᵀ，奇异值在中间的 Σ 上")
print("=" * 60)
G = torch.randn(4, 4)
U, S, Vh = torch.linalg.svd(G)
print("U 形状:", tuple(U.shape), " S(奇异值):", [round(v,3) for v in S.tolist()], " Vh 形状:", tuple(Vh.shape))
recon = U @ torch.diag(S) @ Vh                     # 用三者重建回 G
print(f"用 U·diag(S)·Vh 重建 G，与原 G 的最大误差 = {(recon - G).abs().max():.2e}  (≈0 ✓)")
print("→ U、V 是'旋转方向', S 是'拉伸倍数'。svdvals 只取 S、丢掉 U/V\n")

print("=" * 60)
print("例4：低秩近似——只留最大的几个奇异值(连接 MLA 低秩压缩)")
print("=" * 60)
# 造一个'本质低秩'的矩阵(前2个方向强,其余是弱噪声)
base = torch.randn(8, 2) @ torch.randn(2, 8)        # 秩=2 的主体
G = base + 0.05 * torch.randn(8, 8)                 # 加一点小噪声
U, S, Vh = torch.linalg.svd(G)
print("8x8 矩阵的奇异值:", [round(v,2) for v in S.tolist()])
print("(看：前2个大，后面都很小→信息主要在前2个方向，后面是冗余/噪声)\n")
total = (G**2).sum().sqrt()
for k in [1, 2, 4, 8]:
    approx = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]   # 只用前 k 个奇异值重建
    err = (approx - G).norm() / total
    print(f"  只保留前 {k} 个奇异值重建：相对误差 {err*100:5.1f}%")
print("""→ 只留前 2 个奇异值，误差就很小——因为矩阵本质是低秩的。
   这正是 MLA 的思想：K/V 矩阵高度冗余(奇异值前几个大、后面小)，
   用低秩表示(只留大的几个方向)几乎不丢信息，却大幅省显存。""")

print("=" * 60)
print("例5：连接 Muon——正交化 = 把所有奇异值设成 1")
print("=" * 60)
G = torch.randn(5, 5)
U, S, Vh = torch.linalg.svd(G)
ortho = U @ Vh                                       # 丢掉 Σ(等价把奇异值全设1)=理想正交化
print("原始 G 的奇异值      :", [round(v,2) for v in torch.linalg.svdvals(G).tolist()])
print("U@Vh(奇异值设1)的奇异值:", [round(v,2) for v in torch.linalg.svdvals(ortho).tolist()])
print("""→ 把 Σ 换成全 1(即 U·I·Vᵀ=U@Vh)，奇异值就全变 1 → 各方向拉伸一致。
   Muon 的 Newton-Schulz 迭代就是在'不做完整 SVD'的前提下近似算出这个 U@Vh,
   让梯度更新在所有方向上步长均匀。""")
