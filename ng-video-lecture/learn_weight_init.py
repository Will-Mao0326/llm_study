"""
学习：权重初始化 torch.nn.init.normal_(weight, mean=0.0, std=0.02)
对应 gpt.py 的 _init_weights：给 Linear / Embedding 的权重设定初始值。

本文件想讲清三件事：
  1. mean/std 是「指定的配方」，用来「生成」随机数，不是从权重「算出来」的；
  2. 它作用于「整个张量的每个元素」，逐元素独立抽样，不是逐行计算；
  3. 对比 LayerNorm —— 那才是「从数据逐行算 mean/std」，方向正好相反。

运行方式：
    python learn_weight_init.py
纯 CPU，矩阵故意用小尺寸，方便逐个数看清楚。
"""

import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

print("=" * 64)
print("一、normal_ 把一个小矩阵填成「均值0、标准差0.02」的随机数")
print("=" * 64)

w = torch.empty(3, 4)      # 先建一个 3x4 的空矩阵（里面是未初始化的垃圾值）
print("填充前 w（未初始化，数值随机无意义）:\n", w)

torch.nn.init.normal_(w, mean=10.0, std=1.02)   # 就地填充：从 N(0, 0.02^2) 抽样
print("\n填充后 w（每个元素都是接近0的小随机数）:\n", w)
print("""
观察：填充后每个数都很小（大多在 ±0.02 附近）。
注意 normal_ 结尾的下划线 = 就地修改，直接改 w 本身。
""")

# ==== APPEND_MARKER ====

print("=" * 64)
print("二、证明 mean/std 是「指定的配方」——生成，不是计算")
print("=" * 64)
print("""
方向：我们把 mean=0、std=0.02 当作「随机数生成器的参数」去造数。
      如果反过来测量生成结果的均值/标准差，应该「接近」我们指定的值。
      样本越多，越接近（大数定律）。下面用一个较大的样本验证。
""")
big = torch.empty(100000)                      # 10万个数（不显示，只统计）
torch.nn.init.normal_(big, mean=0.0, std=0.02)
print(f"指定的  mean=0.0000, std=0.0200")
print(f"实测的  mean={big.mean().item():.4f}, std={big.std().item():.4f}  <- 接近指定值")
print("=> 说明 mean/std 是「输入的配方」，生成的数据围绕它波动；不是先有数据再算出来的。")

print("\n" + "=" * 64)
print("三、逐元素独立抽样，不是「逐行计算」")
print("=" * 64)
w2 = torch.empty(4, 5)
torch.nn.init.normal_(w2, mean=0.0, std=0.02)
print("一个 4x5 的初始化结果:\n", w2)
print("\n每一行各自的均值:", [round(v, 4) for v in w2.mean(dim=1).tolist()])
print("""
观察：每行的均值都【不等于】0，而且各不相同。
=> 这恰恰说明 normal_ 没有「逐行把均值强制成0」，
   它只是让【整个矩阵的每个元素】都独立地从同一个分布 N(0,0.02^2) 抽样。
   "均值为0" 是这个分布的性质（大量样本才体现），不是对每一行的强制约束。
""")

# ==== APPEND_MARKER2 ====

print("=" * 64)
print("四、bias 用 zeros_ 初始化为全 0（对应 gpt.py 里偏置置零）")
print("=" * 64)
b = torch.empty(5)
torch.nn.init.zeros_(b)
print("zeros_ 后的 bias:", b.tolist(), " <- 全部置0")

print("\n" + "=" * 64)
print("五、对比 LayerNorm：它才是「从数据逐行计算 mean/std」——方向相反")
print("=" * 64)
print("""
权重初始化：mean/std 是「给定的」，用来【生成】随机权重（上面几节）。
LayerNorm ：mean/std 是【从输入数据算出来的】，而且【逐行(逐向量)】算，用来归一化。
下面用一个每行尺度差很大的输入，看 LayerNorm 如何逐行算出统计量并归一化。
""")
ln = nn.LayerNorm(4)
x = torch.tensor([[1., 2., 3., 4.],
                  [100., 200., 300., 400.]])
print("输入 x（两行尺度差100倍）:\n", x)
print("\nLayerNorm 逐行【计算】出的均值:", x.mean(dim=-1).tolist())
print("LayerNorm 逐行【计算】出的标准差:", [round(v,4) for v in x.std(dim=-1, unbiased=False).tolist()])
out = ln(x)
print("\n归一化后（每行各自被拉到均值≈0、标准差≈1）:\n", out)
print("归一化后每行均值:", [round(v,4) for v in out.mean(dim=-1).tolist()])
print("""
=> 看出区别了吗：
   - 权重初始化：你【给】mean/std，它【造】数据（整张量逐元素，同一分布）；
   - LayerNorm ：它从数据【逐行算】mean/std，再拿去归一化。
   两者方向相反，别混淆。
""")

print("=" * 64)
print("六、呼应 gpt.py 的 _init_weights")
print("=" * 64)
print("""
gpt.py 里对每个子模块做的就是本文件演示的操作：
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)   # 第一、二、三节
        if module.bias is not None:
            nn.init.zeros_(module.bias)                       # 第四节
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)

一句话：初始化 = 用「给定的 mean/std 配方」为整张权重逐元素生成小随机数；
        std=0.02 让初始权重都很小，训练更稳（GPT-2 的经验值）。
""")

