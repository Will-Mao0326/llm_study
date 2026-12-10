"""
learn_layernorm.py —— 用小例子理解 nn.LayerNorm（并对比 RMSNorm）

nn.LayerNorm(dim)：对每个样本自己的最后一维(长度 dim)做标准化
    y = (x - mean) / sqrt(var + eps) * gamma + beta
    - 对每个 token 各算各的，和 batch、和其它 token 无关
    - gamma(初值1)/beta(初值0) 是可学习参数

运行：python learn_layernorm.py
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

print("=" * 60)
print("例1：手算 vs nn.LayerNorm，验证公式")
print("=" * 60)
x = torch.tensor([2.0, 4.0, 4.0, 6.0])          # 一个 token 的 4 维向量
mean = x.mean()                                  # 均值 = 4
var = x.var(unbiased=False)                      # 方差(有偏) = 2
manual = (x - mean) / torch.sqrt(var + 1e-5)     # 手动标准化
print("x          =", x.tolist())
print("mean =", mean.item(), " var =", var.item())
print("手算标准化  =", [round(v, 4) for v in manual.tolist()])

ln = nn.LayerNorm(4)                             # gamma=1, beta=0（默认）
print("LayerNorm  =", [round(v, 4) for v in ln(x).tolist()])
print("→ 两者一致；标准化后均值≈0、方差≈1\n")
print("=" * 60)
print("例2：对每个 token 各算各的（和 batch 无关）")
print("=" * 60)
# (B=2, T=3, C=4)：2条序列、每条3个token、每个token 4维
x = torch.randn(2, 3, 4) * 5 + 10               # 故意弄成均值~10、尺度大的数
ln = nn.LayerNorm(4)
y = ln(x)
print("输入 x 形状:", tuple(x.shape))
print("某个token归一化前:", [round(v,2) for v in x[0,0].tolist()])
print("该token归一化后  :", [round(v,2) for v in y[0,0].tolist()])
print("归一化后每个token的均值(应≈0):\n", y.mean(dim=-1).round(decimals=3))
print("归一化后每个token的方差(应≈1):\n", y.var(dim=-1, unbiased=False).round(decimals=3))
print("→ 6个token各自被拉到均值0方差1，互不影响\n")

print("=" * 60)
print("例3：gamma/beta 可学习参数")
print("=" * 60)
ln = nn.LayerNorm(4)
print("gamma(weight) 初值:", ln.weight.data.tolist(), " ← 初始全1")
print("beta (bias)   初值:", ln.bias.data.tolist(), "   ← 初始全0")
print("→ 训练中它们会被更新，让网络按需调整每一维的尺度/偏移\n")

print("=" * 60)
print("例4：对比 RMSNorm（deepseek_lite.py 用的）")
print("=" * 60)
x = torch.tensor([2.0, 4.0, 4.0, 6.0])
# LayerNorm：减均值 + 除标准差
ln_out = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-6)
# RMSNorm：不减均值，只除均方根(RMS)
rms = torch.sqrt(x.pow(2).mean() + 1e-6)
rms_out = x / rms
print("x               =", x.tolist())
print("LayerNorm(减均值):", [round(v,4) for v in ln_out.tolist()])
print("RMSNorm (不减均值):", [round(v,4) for v in rms_out.tolist()])
print("""→ 区别：LayerNorm 先减均值再除标准差(+beta)；
   RMSNorm 不减均值、只按均方根缩放(无 beta)，更省更快，效果相当。
   moe_gpt.py 用 LayerNorm，deepseek_lite.py 用 RMSNorm。""")

print("\n" + "=" * 60)
print("例5：官方 nn.LayerNorm vs nn.RMSNorm（同一张量，直接对比）")
print("=" * 60)
# 注意：nn.RMSNorm 需要 PyTorch >= 2.4
print("torch 版本:", torch.__version__, " 有 nn.RMSNorm:", hasattr(nn, "RMSNorm"))

x = torch.tensor([[2.0, 4.0, 4.0, 6.0],
                  [1.0, 1.0, 1.0, 9.0]])        # 两个 token，故意第2个很偏
ln = nn.LayerNorm(4)                             # gamma=1, beta=0
rms = nn.RMSNorm(4)                              # gamma=1（无 beta）

ln_y = ln(x)
rms_y = rms(x)
for i in range(2):
    print(f"\ntoken{i}  输入        : {x[i].tolist()}")
    print(f"       LayerNorm   : {[round(v,4) for v in ln_y[i].tolist()]}  均值={ln_y[i].mean():.3f}")
    print(f"       RMSNorm     : {[round(v,4) for v in rms_y[i].tolist()]}  均值={rms_y[i].mean():.3f}")

print("""
观察：
- LayerNorm 输出每行均值≈0（因为减了均值，被"居中"），有正有负。
- RMSNorm  不减均值 → 输出均值不为0，保留了原始的正负与偏移。
- 两者都把"尺度/能量"归一化了，只是 LayerNorm 多做了"居中"这一步。
- 参数上：LayerNorm 有 weight(γ)+bias(β)；RMSNorm 只有 weight(γ)。""")
print("LayerNorm 参数:", [n for n,_ in ln.named_parameters()])
print("RMSNorm  参数:", [n for n,_ in rms.named_parameters()])

