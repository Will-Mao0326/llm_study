"""
learn_looped_lm.py —— 理解循环/递归深度线：Universal Transformer / Ouro / Mixture-of-Recursions

核心思想：普通 Transformer 堆 N 个【各自独立】的层；循环深度则【复用同一层】跑 N 遍。
    - 省参数：N 遍共享一套权重 → 参数量 = 1 层，但"有效深度" = N
    - MoR(Mixture-of-Recursions)：让【每个 token 自己决定循环几遍】(难的多循环、简单的少循环)

对照周报：Universal Transformers(2018) / Ouro Looped LM(2510.25741) / MoR(2507.10524)。
运行：python learn_looped_lm.py
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

n_embd = 64

class Block(nn.Module):
    # 用一个极简层代表"一个 Transformer Block"(真实里是注意力+FFN)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, n_embd), nn.ReLU(), nn.Linear(n_embd, n_embd))
    def forward(self, x):
        return x + self.net(x)        # 残差

class StackedLM(nn.Module):
    # 普通做法：N 个【独立】Block 堆叠
    def __init__(self, n_layer):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(n_layer)])
    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

class LoopedLM(nn.Module):
    # 循环做法：只有【1 个】Block，反复跑 n_loop 遍(权重共享)
    def __init__(self, n_loop):
        super().__init__()
        self.block = Block()
        self.n_loop = n_loop
    def forward(self, x):
        for _ in range(self.n_loop):
            x = self.block(x)         # 每遍用同一套权重
        return x
def n_params(m):
    return sum(p.numel() for p in m.parameters())

print("=" * 60)
print("例1：堆叠 vs 循环 —— 同样6层'深度'，参数量差6倍")
print("=" * 60)
stacked = StackedLM(n_layer=6)      # 6 个独立层
looped  = LoopedLM(n_loop=6)        # 1 个层循环 6 遍
x = torch.randn(2, 10, n_embd)      # (B,T,C)
print(f"StackedLM(6个独立层) 参数量 = {n_params(stacked):,}")
print(f"LoopedLM (1层循环6遍) 参数量 = {n_params(looped):,}")
print(f"比值 ≈ {n_params(stacked)/n_params(looped):.1f}x")
print(f"两者输出形状都是 {tuple(looped(x).shape)}，计算量相近(都过6遍)，但循环版参数少6倍")
print("→ 这就是循环深度的卖点：用【少参数】换【大有效深度】")

print("\n" + "=" * 60)
print("例2：有效深度 —— 循环遍数越多，变换越深(同一套权重)")
print("=" * 60)
block_once = LoopedLM(n_loop=1)
x0 = torch.randn(1, 1, n_embd)
prev = x0
for loops in [1, 2, 4, 8]:
    m = LoopedLM(n_loop=loops)
    m.block.load_state_dict(block_once.block.state_dict())   # 用同一套权重
    out = m(x0)
    drift = (out - x0).norm().item()
    print(f"  循环 {loops} 遍：输出相对输入的变化量 = {drift:.3f}")
print("→ 同一套权重反复作用，表示被逐步'精炼'得更深，无需增加参数")
print("\n" + "=" * 60)
print("例3：Mixture-of-Recursions(MoR) —— 每个 token 自己决定循环几遍")
print("=" * 60)
# 一个路由器给每个 token 打分，决定它要递归(循环)几次：难的多循环、简单的少循环
class MoR(nn.Module):
    def __init__(self, max_loop=4):
        super().__init__()
        self.block = Block()
        self.router = nn.Linear(n_embd, 1)   # 给每个 token 打一个"难度分"
        self.max_loop = max_loop
    def forward(self, x):
        # 根据难度分决定每个 token 循环几遍(0~max_loop)
        score = torch.sigmoid(self.router(x)).squeeze(-1)      # (B,T) 0~1
        loops = (score * self.max_loop).round().int()           # 映射成循环次数
        out = x.clone()
        for step in range(self.max_loop):
            mask = (loops > step).unsqueeze(-1).float()         # 还需继续循环的 token
            out = out + mask * (self.block(out) - out)          # 只更新还需循环的 token
        return out, loops

torch.manual_seed(1)
mor = MoR(max_loop=4)
x = torch.randn(1, 6, n_embd)
_, loops = mor(x)
print("6 个 token 各自被分配的循环次数：", loops[0].tolist())
print("""→ 关键区别：
   - Universal Transformer / Ouro：所有 token 循环【固定】遍数(共享权重)。
   - MoR：每个 token【自适应】循环次数——简单token少算、难token多算，省算力又聚焦。
   这就是'递归深度'从固定走向'按需分配'的演进(类比 MoE 对专家的按需路由)。""")
