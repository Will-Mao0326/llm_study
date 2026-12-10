"""
学习 nn.Linear —— 以 gpt.py 中的这行为例：
    self.key = nn.Linear(n_embd, head_size, bias=False)

运行方式：
    python learn_nn_linear.py

本文件不依赖 GPU，纯 CPU 即可运行，边看输出边理解。
"""

import torch
import torch.nn as nn

torch.manual_seed(0)  # 固定随机种子，保证每次运行结果一致，方便对照

print("=" * 60)
print("一、nn.Linear 是什么？")
print("=" * 60)
print("""
nn.Linear(in_features, out_features, bias=True) 是一个「全连接层 / 线性层」。
它做的运算是一次线性变换：   y = x @ W^T + b

  - in_features : 输入向量的维度（每个样本进来有多少个数）
  - out_features: 输出向量的维度（每个样本出去有多少个数）
  - W (weight)  : 可学习的权重矩阵，形状 (out_features, in_features)
  - b (bias)    : 可学习的偏置向量，形状 (out_features,)；bias=False 时没有它

本质：把一个 in_features 维的向量，通过矩阵乘法「投影」成 out_features 维的向量。
""")

# ---- 用 gpt.py 里的真实数值来演示 ----
n_embd = 384      # gpt.py 里每个 token 的嵌入维度
head_size = 64    # 单个注意力头的维度

key = nn.Linear(n_embd, head_size, bias=False)   # 复刻 gpt.py 那一行
print(f"key = nn.Linear({n_embd}, {head_size}, bias=False)")
print("权重 weight 形状:", key.weight.shape)      # (64, 384)
print("偏置 bias:", key.bias)                     # None，因为 bias=False
print()

# ==== APPEND_MARKER ====

print("=" * 60)
print("二、亲手验证：y = x @ W^T  （bias=False 时没有 +b）")
print("=" * 60)

x = torch.randn(1, n_embd)          # 一个 384 维的输入向量（1 个样本）
y = key(x)                          # 用 nn.Linear 计算
y_manual = x @ key.weight.T         # 自己按公式手算：x 乘 权重的转置

print("输入 x 形状 :", x.shape)      # (1, 384)
print("输出 y 形状 :", y.shape)      # (1, 64)  —— 384 维被投影成了 64 维
print("nn.Linear 结果和手算是否一致:", torch.allclose(y, y_manual, atol=1e-6))
print("=> 说明 nn.Linear 内部就是在做一次矩阵乘法 x @ W^T")
print()

print("=" * 60)
print("三、bias=True vs bias=False 的区别")
print("=" * 60)
lin_with_bias = nn.Linear(4, 3, bias=True)    # 带偏置
lin_no_bias   = nn.Linear(4, 3, bias=False)   # 不带偏置
print("bias=True  的 bias:", lin_with_bias.bias.shape, "-> 会额外加上一个可学习向量 b")
print("bias=False 的 bias:", lin_no_bias.bias, "-> 没有 b，只做纯矩阵乘法")
print("""
为什么注意力里的 key/query/value 用 bias=False：
  这三个投影后面紧接着要做点积、softmax 等运算，加不加偏置对表达能力影响很小，
  去掉 bias 可以少一点参数、让计算更干净。这是 Transformer 的常见做法。
""")

print("=" * 60)
print("四、还原 gpt.py 的真实场景：处理 (B, T, C) 三维输入")
print("=" * 60)
B, T, C = 2, 5, n_embd    # 批大小2，序列长度5，每个 token 384 维
x = torch.randn(B, T, C)  # 模拟一批 token 的嵌入向量
k = key(x)                # 和 gpt.py 的 Head.forward 里 k = self.key(x) 完全一样

print(f"输入 x 形状: {tuple(x.shape)}   (B={B}, T={T}, C={C})")
print(f"输出 k 形状: {tuple(k.shape)}   (B, T, head_size)")
print("""
关键点：nn.Linear 只对「最后一个维度」做变换（384 -> 64），
前面的 B、T 维度原样保留。也就是说，它对序列里每个位置的向量
「各自独立地」投影一次，互不干扰。这正是 gpt.py 里对每个 token
同时算出 key / query / value 的方式。
""")

print("=" * 60)
print("五、小结")
print("=" * 60)
print("""
self.key = nn.Linear(n_embd, head_size, bias=False) 干的事：
  1. 建一个可学习权重矩阵 W，形状 (head_size, n_embd) = (64, 384)；
  2. 前向时把每个 token 的 384 维向量，通过 x @ W^T 投影成 64 维的 key 向量；
  3. bias=False 表示不加偏置，只做纯线性投影；
  4. 对 (B,T,384) 输入，只变换最后一维，得到 (B,T,64)，逐位置独立处理。

一句话：nn.Linear 就是「可学习的矩阵乘法」，负责把向量从一个维度空间
投影到另一个维度空间——注意力用它生成 query/key/value 三种表示。
""")

print("=" * 60)
print("六、小矩阵演示：(2, 3, 4)  ->  (2, 3, 2)，看清「只变最后一维」")
print("=" * 60)
print("""
我们用一个很小的例子，把每一步的输入输出都打印出来。
把三个维度理解成： (B=2 个句子, T=3 个位置/token, C=4 维特征)
目标：用 nn.Linear(4, 2) 把每个 token 的 4 维特征 -> 2 维，
     形状从 (2,3,4) 变成 (2,3,2)，而 B=2、T=3 保持不变。
""")

# 为了看清楚，手动构造一个数值规整的输入，而不是随机数
x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
print("【输入 x】形状:", tuple(x.shape))
print(x)
print("""
解读：x 里一共有 2*3=6 个 token，每个 token 是一个长度为 4 的向量。
例如 x[0, 0] = [0,1,2,3] 是第 0 个句子、第 0 个位置那个 token 的 4 维特征。
""")

# 定义线性层：输入最后一维 4 -> 输出最后一维 2
layer = nn.Linear(4, 2, bias=False)
print("【线性层】nn.Linear(4, 2, bias=False)")
print("权重 W 形状:", tuple(layer.weight.shape), "  (out=2, in=4)")
print(layer.weight)
print()

# 前向：一次调用，整批处理
y = layer(x)
print("【输出 y】形状:", tuple(y.shape), "  <- 最后一维 4 变成了 2，前面 2、3 不变")
print(y)
print()

print("-" * 60)
print("验证 1：输出里每个位置，只由输入对应位置那一个 4 维向量决定")
print("-" * 60)
# 单独把第 0 句、第 0 个位置的向量拿出来，手动过一遍线性层
one_token = x[0, 0]                 # 取出 [0,1,2,3]，形状 (4,)
one_out = one_token @ layer.weight.T  # 手算：(4,) @ (4,2) -> (2,)
print("单独取 x[0,0] =", one_token.tolist())
print("手算 x[0,0] @ W^T =", one_out.tolist())
print("整批结果里的 y[0,0] =", y[0, 0].tolist())
print("两者一致:", torch.allclose(one_out, y[0, 0], atol=1e-6))
print("=> 说明 y[0,0] 只跟 x[0,0] 有关，和其他 token（如 x[0,1]、x[1,2]）无关，互不干扰。")
print()

print("-" * 60)
print("验证 2：等价于「把 6 个 token 拉平，逐个投影，再摆回原形状」")
print("-" * 60)
x_flat = x.reshape(2 * 3, 4)        # (6, 4)：把 B、T 合并，看成 6 个独立向量
print("拉平后 x_flat 形状:", tuple(x_flat.shape), " (6 个 token，各 4 维)")
y_flat = layer(x_flat)              # (6, 2)：对 6 个向量各投影一次
print("投影后 y_flat 形状:", tuple(y_flat.shape))
y_back = y_flat.reshape(2, 3, 2)    # 再摆回 (2,3,2)
print("摆回原形状:", tuple(y_back.shape))
print("和直接对 (2,3,4) 调用的结果一致:", torch.allclose(y_back, y, atol=1e-6))
print("""
=> 这就是「只对最后一维做变换」的本质：
   nn.Linear 把前面所有维度(B、T)都当成「一批互相独立的样本」，
   对每个样本的最后一维向量各自做同一个矩阵乘法。
   所以 (2,3,4)->(2,3,2) 里，2 和 3 原样保留，只有 4->2 发生了变化。

   对应到 gpt.py：(B, T, 384) 经过 nn.Linear(384, 64) 得到 (B, T, 64)，
   就是对每个 token 的 384 维向量各自独立投影成 64 维，句子数 B、
   位置数 T 完全不变。
""")

print("=" * 60)
print("七、升维的例子：out_features > in_features（4 -> 16）")
print("=" * 60)
print("""
前面 384->64、4->2 都是「降维」(out < in)。但 nn.Linear 同样能「升维」，
只要把 out_features 设得比 in_features 大即可。gpt.py 的 FeedFoward 就先升维：
    nn.Linear(n_embd, 4 * n_embd)   # 384 -> 1536，放大到 4 倍
这里用小例子 4 -> 16（同样放大 4 倍）来演示。
""")

# 升维层：输入 4 维 -> 输出 16 维（out > in）
up = nn.Linear(4, 16, bias=False)
print("【升维层】nn.Linear(4, 16, bias=False)")
print("权重 W 形状:", tuple(up.weight.shape), "  (out=16, in=4) —— 行数 > 列数")
print()

x1 = torch.randn(2, 3, 4)          # 还是 (B=2, T=3, C=4)
y1 = up(x1)
print("输入形状:", tuple(x1.shape), " -> 输出形状:", tuple(y1.shape), " (最后一维 4 变 16)")
print()

print("-" * 60)
print("降维 vs 升维 对照：只有最后一维在变，规则完全一样")
print("-" * 60)
down = nn.Linear(4, 2, bias=False)   # 降维
print(f"降维 nn.Linear(4, 2) : (2,3,4) -> {tuple(down(x1).shape)}   (4 -> 2，变小)")
print(f"升维 nn.Linear(4,16) : (2,3,4) -> {tuple(y1.shape)}  (4 -> 16，变大)")
print("""
=> 升维和降维在用法/规则上没有任何区别，都是「x @ W^T」，
   只是权重矩阵 W 的形状不同(降维行少、升维行多)，决定了输出维度大小。

为什么要升维？(呼应 gpt.py 的 FeedFoward)
   先升到更宽的空间(4->16 或 384->1536)，给网络更大的「表达/计算空间」，
   配合 ReLU 做非线性加工，再用另一个 nn.Linear 降回原维度。
   这就是前馈网络「先胖后瘦」结构的由来。
""")


