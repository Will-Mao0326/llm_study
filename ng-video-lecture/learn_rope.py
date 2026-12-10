"""
learn_rope.py —— 理解 RoPE 旋转位置编码，以及"为什么这样做合理且有效"

RoPE 核心思想：不给 token "加"一个位置向量，而是把 q/k 向量按它所在的位置"旋转"一个角度。
    - 第 m 个位置：旋转 m 份角度
    - 神奇性质：旋转后 q·k 的结果【只取决于两者的相对距离 (m-n)】，与绝对位置无关
      → 这正是它编码"相对位置"、且能外推到任意长度的根本原因。

对照 deepseek_lite.py 的 precompute_rope / apply_rope。
运行：python learn_rope.py
"""

import torch
import math

torch.manual_seed(0)

def rope_tables(dim, max_len, base=10000.0):
    # 每对维度一个旋转频率；位置越靠后转得越多；高维转得越慢(频率低)
    theta = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))  # (dim/2,)
    pos = torch.arange(max_len).float()                              # (max_len,)
    freqs = torch.outer(pos, theta)                                  # (max_len, dim/2) 每个位置×每个频率的角度
    return freqs.cos(), freqs.sin()

def apply_rope_1d(x, pos, cos, sin):
    # 给单个向量 x(dim,) 施加"第 pos 个位置"的旋转
    x1, x2 = x[0::2], x[1::2]            # 相邻两维当复数的实部/虚部
    c, s = cos[pos], sin[pos]           # 该位置的旋转角 cos/sin
    xr1 = x1 * c - x2 * s               # 旋转公式(复数乘 e^{iθ})
    xr2 = x1 * s + x2 * c
    return torch.stack([xr1, xr2], dim=-1).flatten()
print("=" * 64)
print("例1：最简直觉——RoPE 就是按位置把向量'旋转'(以 dim=2 为例)")
print("=" * 64)
cos2, sin2 = rope_tables(2, 8)              # dim=2：一个二维向量，整体旋转
v = torch.tensor([1.0, 0.0])                # 指向 x 轴正方向的向量
for pos in [0, 1, 2, 4]:
    r = apply_rope_1d(v, pos, cos2, sin2)
    ang = math.degrees(math.atan2(r[1].item(), r[0].item()))
    print(f"位置 {pos}: 向量 {[round(c,3) for c in r.tolist()]}  (相对x轴 {ang:6.1f}°)")
print("→ 同一个向量，位置越靠后被旋转得越多；位置信息'编码在角度里'\n")

print("=" * 64)
print("例2：【核心】旋转后 q·k 只取决于相对距离 (m-n)，与绝对位置无关")
print("=" * 64)
dim = 8
cos, sin = rope_tables(dim, 200)
q = torch.randn(dim)                        # 固定一个 q
k = torch.randn(dim)                        # 固定一个 k
print("把 q 放在位置 m、k 放在位置 n，看旋转后点积 q_m · k_n：\n")
print(f"{'m':>4}{'n':>4}{'相对距离 m-n':>12}{'点积 q_m·k_n':>16}")
for m, n in [(2, 5), (10, 13), (50, 53), (100, 103),   # 这几组相对距离都是 -3
             (5, 2), (20, 25)]:
    qm = apply_rope_1d(q, m, cos, sin)
    kn = apply_rope_1d(k, n, cos, sin)
    print(f"{m:>4}{n:>4}{m-n:>12}{(qm @ kn).item():>16.5f}")
print("""
观察：相对距离 m-n 相同的几组(如 2→5、10→13、50→53、100→103 都是 -3)，
     点积完全相等！绝对位置变了，但只要'相距多远'一样，注意力分数就一样。
→ 这就是 RoPE 编码【相对位置】的数学本质。""")
print("\n" + "=" * 64)
print("例3：为什么能'外推'——位置嵌入表 vs RoPE")
print("=" * 64)
block_size = 16                              # 假设'训练长度'只有 16
# 位置嵌入表(moe_gpt.py 做法)：只有 block_size 行，超出就没有向量
pos_table = torch.randn(block_size, dim)
print(f"位置嵌入表只有 {block_size} 行(训练长度)。")
try:
    _ = pos_table[20]                        # 想取第 20 个位置
except IndexError as e:
    print("  → 取第 20 个位置：IndexError！表里根本没有，超长直接失效 ✗")
# RoPE：是公式，任意位置都能算
cos_big, sin_big = rope_tables(dim, 100000)  # 想多长算多长
r = apply_rope_1d(q, 9999, cos_big, sin_big) # 第 9999 个位置照样算
print(f"  → RoPE 算第 9999 个位置：没问题，公式对任意位置都成立 ✓ (如 {[round(c,2) for c in r[:3].tolist()]}...)")
print("→ 这就是为什么 RoPE 能把上下文从几K外推到 128K，而位置表做不到\n")

print("=" * 64)
print("例4：RoPE 不含可学习参数 & 不改变向量长度(模长)")
print("=" * 64)
before = q.norm().item()
after = apply_rope_1d(q, 42, cos, sin).norm().item()
print(f"旋转前模长 = {before:.4f}, 旋转后模长 = {after:.4f}  → 旋转只转方向、不改长度")
print("RoPE 的 cos/sin 是固定公式算的，没有可学习参数(省参数、不会训歪)\n")

print("=" * 64)
print("为什么 RoPE 合理且有效（小结）")
print("=" * 64)
print("""1. 相对位置更符合语言本质：'两个词相距多远'通常比'在全文第几个'更有用；
   例2 证明了旋转后点积只依赖相对距离 → 注意力天然感知远近。
2. 能长度外推：是公式不是查表，任意长度都能算(例3) → 支撑长上下文(4K→128K)。
3. 零参数、不改模长(例4)：省参数、数值稳定、不会把位置'训歪'。
4. 每层注意力都重新旋转 q/k：位置信息贯穿深层，不像嵌入表只在输入加一次。
对照：moe_gpt.py=可学习绝对位置表(加在输入,受 block_size 限制)；
     deepseek_lite.py=RoPE(旋转 q/k,相对位置,可外推)。""")
