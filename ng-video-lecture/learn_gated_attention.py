"""
learn_gated_attention.py —— 理解 sink attention(隐式门控) vs 显式 Head-wise Gated Attention
                            以及周报里的 key_bias 升级(query 条件化门控)

接上你学过的 attention sink。核心一句话：
  - sink attention：给 softmax 加一个"虚拟 key(logit=β, value=0)"，真实 key 的权重和会 <1，
    "漏"给 sink 的那部分相当于把输出整体缩小 → 这就是【隐式门控】g=σ(LSE−β)，不花额外参数。
  - 显式 Gated Attention(gated-attn)：另学一个 gate 网络 g=σ(w·x)，显式乘到注意力输出上，更灵活但多参数。
  - 周报的 key_bias：给真实 key 加偏置 b_h，把 sink 的隐式门控升级成【query 条件化】，接近 gated-attn。

对照周报2「隐式门控逼近显式 Head-wise Gated Attention」。运行：python learn_gated_attention.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)

T, d = 6, 8                      # T 个真实 key，维度 d
q = torch.randn(d)              # 一个 query
K = torch.randn(T, d)           # 真实 key
V = torch.randn(T, d)           # 真实 value
logits = (K @ q) / d ** 0.5     # 该 query 对各真实 key 的注意力 logits

print("=" * 64)
print("例1：sink 的本质 —— 虚拟 key 吸走一部分注意力 = 隐式门控")
print("=" * 64)
def sink_attention(logits, V, beta):
    ext = torch.cat([logits, torch.tensor([beta])])   # 末尾追加 sink 的 logit=β
    w_ext = F.softmax(ext, dim=-1)                      # 对 [真实keys, sink] 一起 softmax
    w_real = w_ext[:-1]                                 # 真实 key 的权重(和 <1)
    gate = w_real.sum()                                 # 漏给 sink 的补数 = 真实权重和 = 隐式门控值
    out = w_real @ V                                    # sink 的 value=0，不贡献输出
    return out, gate

out0, g0 = sink_attention(logits, V, beta=4.0)
lse = torch.logsumexp(logits, dim=0)                    # LSE = log Σ exp(logits)
print(f"真实 key 权重之和(门控 g)      = {g0:.4f}")
print(f"用公式 σ(LSE − β) 算的门控     = {torch.sigmoid(lse - 4.0):.4f}")
print("→ 两者相等，证明：sink 让真实权重和 = g = σ(LSE−β)，等于给输出乘了个门控 g")
print("\n" + "=" * 64)
print("例2：β 越大，门越关 —— 隐式门控缩放输出")
print("=" * 64)
print(f"{'β(sink init)':>14}{'门控 g=σ(LSE−β)':>20}{'输出范数 ||out||':>20}")
for beta in [0.0, 4.0, 6.0, 8.0]:
    out, g = sink_attention(logits, V, beta)
    print(f"{beta:>14.1f}{g.item():>20.4f}{out.norm().item():>20.4f}")
print("→ β 越大(sink logit 越高)，真实 key 漏给 sink 的越多，门控 g 越小、输出被压得越小。")
print("  这就是'隐式门控'：不额外加网络，光靠一个可学习 β_h 就能给每个 head 做门控。")

print("\n" + "=" * 64)
print("例3：显式 Gated Attention(gated-attn) —— 另学一个独立门控网络")
print("=" * 64)
x = torch.randn(d)                         # 当前 token 的隐藏向量
w_gate = torch.randn(d)                    # 独立的 gate 投影(可学习参数)
g_explicit = torch.sigmoid(w_gate @ x)     # g = σ(w·x)，与注意力分布无关
w = F.softmax(logits, dim=-1)
out_attn = w @ V                           # 普通注意力输出(无 sink)
out_gated = g_explicit * out_attn          # 显式门控：g 直接乘到输出上
print(f"显式门控 g = σ(w·x)       = {g_explicit.item():.4f}  (由独立 gate 网络决定)")
print(f"门控前 ||out||            = {out_attn.norm().item():.4f}")
print(f"门控后 ||g·out||          = {out_gated.norm().item():.4f}")
print("""→ 对比：
   sink(隐式)：g=σ(LSE−β) 由注意力 logits【顺带】算出，零额外参数，但 g 不够自由。
   gated-attn(显式)：g=σ(w·x) 由【独立】gate 网络学，表达更强，但多一组参数+计算。""")
print("\n" + "=" * 64)
print("例4：周报的 key_bias 升级 —— 把 sink 的隐式门控变成 query 条件化")
print("=" * 64)
print("""做法：给每个真实 key 于 RoPE 之后加同一个 per-head 偏置 b_h。
因为 ⟨q, b_h⟩ 对所有真实 key 是【同一常数】，它只整体平移 logits(进而平移 LSE)、
不改变真实 key 之间的相对分布 → 等于把门控升级成 g=σ(LSE + ⟨q,b⟩ − β)，受 query 调制。""")
b_h = torch.randn(d) * 0.5                       # per-head key 偏置
beta = 4.0
# 不加 key_bias
g_plain = torch.sigmoid(torch.logsumexp(logits, 0) - beta)
# 加 key_bias：每个真实 key 的 logit 都 +⟨q,b⟩(同一常数)
shift = (q @ b_h) / d ** 0.5
g_keybias = torch.sigmoid(torch.logsumexp(logits + shift, 0) - beta)
# 验证"相对分布不变"
w_plain = F.softmax(logits, dim=-1)
w_shift = F.softmax(logits + shift, dim=-1)
print(f"⟨q,b⟩/√d 这个平移量         = {shift.item():+.4f}")
print(f"门控 g(无 key_bias)         = {g_plain.item():.4f}")
print(f"门控 g(加 key_bias)         = {g_keybias.item():.4f}  ← 被 query 调制后变了")
print(f"真实 key 相对权重是否改变？最大差 = {(w_plain - w_shift).abs().max().item():.2e}  (≈0，不变 ✓)")
print("→ key_bias 只动'门控强度'(受 query 影响)，不动'注意力分配给谁'——轻量地逼近 gated-attn。")

print("\n" + "=" * 64)
print("对接周报2 那张 β=4 vs gated-attn 表")
print("=" * 64)
print("""周报结论(现在你能读懂了)：
- gated-attn(显式门控) 在 lm loss / 18大BPB / in-house BPB / 长上下文 S_NIAH@8k 上整体更优。
- sink + key_bias 里 β=4 最优，但仍差于 gated-attn(例4 的 query 条件化还不够强)。
- β=8 虽然 gate 最稀疏、分布最像 gated-attn，但 loss/BPB 反而最差 →
  【仅匹配 gate 的稀疏程度，无法复现 gated-attn 的性能】：
  说明 gated-attn 的收益不只来自'门控稀疏度'，还来自它独立 gate 网络的表达自由度。
- 术语：BPB=bits per byte(越低越好的建模指标)；S_NIAH=大海捞针(越高越好的长文检索)。""")
