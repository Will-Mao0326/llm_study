"""
学习：为什么「下三角矩阵」可以做因果掩码(causal mask)？
对应 gpt.py 中 Head.forward 里的这两步：
    wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
    wei = F.softmax(wei, dim=-1)

运行方式：
    python learn_causal_mask.py
纯 CPU 即可运行。用一个 T=4 的小例子，把每一步都打印出来。
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)  # 打印更好看

T = 4  # 序列长度：假设只有 4 个 token，位置编号 0,1,2,3

print("=" * 64)
print("背景：wei[i, j] = 第 i 个位置 对 第 j 个位置 的注意力分数")
print("      我们希望：位置 i 只能关注 j <= i（自己和前面），不能看未来 j > i")
print("=" * 64)

# 模拟一批注意力分数（真实代码里是 q @ k^T 算出来的，这里随便造一个方便看）
wei = torch.randn(T, T)
print("\n【第1步】原始注意力分数 wei (T,T)，此时每个位置都能看到所有位置：")
print(wei)

# ==== APPEND_MARKER ====

# 下三角矩阵：主对角线及以下是 1，上方是 0
tril = torch.tril(torch.ones(T, T))
print("\n【第2步】下三角矩阵 tril = torch.tril(torch.ones(T,T))：")
print(tril)
print("""
读法：第 i 行代表「位置 i 能看谁」。
  第 0 行 [1,0,0,0] -> 只能看位置 0（它自己）
  第 1 行 [1,1,0,0] -> 能看位置 0、1
  第 2 行 [1,1,1,0] -> 能看位置 0、1、2
  第 3 行 [1,1,1,1] -> 能看位置 0、1、2、3（全部）
=> 1 在的地方是「允许看」，0 在的地方是「未来，禁止看」。
   下三角的形状天然就等于「每个位置只能看自己及左边」这条规则。
""")

# 把 tril==0（未来位置）的分数替换成 -inf
wei_masked = wei.masked_fill(tril == 0, float('-inf'))
print("【第3步】masked_fill：把 tril==0 的位置(未来)分数设为 -inf：")
print(wei_masked)
print("=> 上三角(未来)全变成 -inf，下三角保留原始分数。\n")

# 对每一行做 softmax，得到归一化的注意力权重
wei_soft = F.softmax(wei_masked, dim=-1)
print("【第4步】softmax(dim=-1)，把每行分数变成「和为1」的权重：")
print(wei_soft)
print("""
关键：softmax 里 exp(-inf) = 0，所以未来位置的权重精确变成 0！
再看每一行(每个位置分配注意力的方式)：
  第 0 行：全部注意力都在位置 0 上，其余为 0
  第 1 行：注意力分布在位置 0、1 上，位置 2、3 为 0
  第 2 行：分布在 0、1、2 上，位置 3 为 0
  第 3 行：分布在全部 4 个位置
=> 每个位置确实只把注意力分给「自己及之前」，未来位置权重为 0。
""")

# 验证每行之和为 1，且上三角(未来)权重为 0
print("【验证】每行权重之和(应为1):", wei_soft.sum(dim=-1).tolist())
print("【验证】未来位置(上三角)权重是否全为0:",
      bool((wei_soft.masked_select(tril == 0) == 0).all()))

print("\n" + "=" * 64)
print("进一步：证明「改变未来 token 不影响当前位置的输出」——即没有偷看")
print("=" * 64)
# 注意力最终输出 = 权重 @ value。这里造一组 value 演示
torch.manual_seed(1)
v = torch.randn(T, 2)          # 每个位置一个 2 维的 value
out = wei_soft @ v             # (T,T) @ (T,2) -> (T,2)，每个位置融合上下文后的输出
print("\n原始 value v：")
print(v)
print("注意力输出 out = wei_soft @ v：")
print(out)

# 现在「篡改未来」：只改最后一个位置(位置3)的 value，看前面位置的输出变不变
v2 = v.clone()
v2[3] = torch.tensor([999.0, -999.0])   # 把未来位置3的内容改得面目全非
out2 = wei_soft @ v2
print("\n把「位置3(最靠后)」的 value 改成极端值后，重新计算输出：")
print(out2)
print("""
对比 out 和 out2：
  - 位置 0、1、2 的输出【完全没变】—— 因为它们对位置3的注意力权重是 0，
    位置3的内容再怎么变也传不到它们那里；
  - 只有位置 3 自己的输出变了(它本来就能看到自己)。
=> 这就从结果上证明了：因果掩码让每个位置真正做到了「看不到、也不受未来影响」，
   模型在预测第 i 个位置时不会「偷看」到后面的答案。这正是 GPT 能做
   自回归语言建模(用前文预测下一个字)的根本前提。
""")

print("=" * 64)
print("小结：为什么下三角能做因果掩码")
print("=" * 64)
print("""
1. 下三角矩阵的「1 的分布」= 「位置 i 只覆盖 j<=i」这条规则的天然形状；
2. 把 0 的位置(未来)分数设为 -inf；
3. softmax 中 exp(-inf)=0，未来位置权重精确归零，被彻底屏蔽；
4. 于是每个位置的输出只由「自己及之前」的信息决定，与未来无关。
""")

