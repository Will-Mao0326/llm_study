"""
新人必备：gpt.py 里用到的核心 PyTorch 模块速览

运行方式：
    python learn_pytorch_modules.py

纯 CPU 即可运行。每个模块都给出：作用 + 可运行的小例子 + 在 gpt.py 里用在哪。
覆盖：nn.Embedding / nn.Linear / nn.LayerNorm / nn.Dropout / nn.ReLU
      / nn.Sequential / nn.ModuleList / F.softmax / F.cross_entropy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

def title(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)

# ---------------------------------------------------------------
title("1. nn.Embedding —— 查找表：把「整数 id」映射成「向量」")
# gpt.py: self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
emb = nn.Embedding(num_embeddings=10, embedding_dim=4)  # 10 个 id，每个用 4 维向量
ids = torch.tensor([1, 5, 9])                           # 3 个 token 的 id
print("输入 id:", ids.tolist(), " 形状", tuple(ids.shape))
print("输出向量形状:", tuple(emb(ids).shape), " (3 个 id -> 3 个 4维向量)")
print("本质：按 id 当行号去表里取对应那一行；表是可学习的。")
print("gpt.py 用途：token/位置 的嵌入表(id/位置 -> 向量)")

# ---------------------------------------------------------------
title("2. nn.Linear —— 线性层：可学习的矩阵乘法，做维度投影")
# gpt.py: self.key = nn.Linear(n_embd, head_size, bias=False)
lin = nn.Linear(4, 2)
x = torch.randn(3, 4)                                   # 3 个样本，各 4 维
print("输入形状:", tuple(x.shape), "-> 输出形状:", tuple(lin(x).shape), "(只变最后一维 4->2)")
print("运算：y = x @ W^T + b；W 形状", tuple(lin.weight.shape))
print("gpt.py 用途：生成 query/key/value、前馈层、输出头 lm_head")

# ==== APPEND_MARKER ====

# ---------------------------------------------------------------
title("3. nn.LayerNorm —— 层归一化：把每个向量拉回均值0、方差1的稳定分布")
# gpt.py: self.ln1 = nn.LayerNorm(n_embd)
ln = nn.LayerNorm(4)
x = torch.tensor([[1., 2., 3., 4.], [10., 20., 30., 40.]])
out = ln(x)
print("输入(两行尺度差很大):\n", x)
print("归一化后(每行各自被拉到均值≈0方差≈1):\n", out)
print("每行均值:", out.mean(dim=-1).tolist(), " 每行标准差:", out.std(dim=-1, unbiased=False).tolist())
print("公式：y = (x-均值)/sqrt(方差+eps) * γ + β；沿「最后一维」逐向量归一化")
print("gpt.py 用途：每个子层前的稳定化(pre-norm) + 最后的 ln_f")

# ---------------------------------------------------------------
title("4. nn.Dropout —— 随机置零：正则化，防过拟合")
# gpt.py: self.dropout = nn.Dropout(dropout)
drop = nn.Dropout(p=0.5)
x = torch.ones(2, 6)
drop.train()                              # 训练模式：随机置零 + 放大补偿
print("训练模式输出(约一半变0，其余放大为1/(1-0.5)=2):\n", drop(x))
drop.eval()                               # 评估模式：原样放行，不丢弃
print("评估模式输出(原样不动):\n", drop(x))
print("gpt.py 用途：注意力权重、投影、前馈后各加一层；eval 时自动关闭")

# ---------------------------------------------------------------
title("5. nn.ReLU —— 激活函数：引入非线性(负数变0，正数保留)")
# gpt.py: 在 FeedFoward 的 nn.Sequential 里
relu = nn.ReLU()
x = torch.tensor([-2., -0.5, 0., 1.5, 3.])
print("输入:", x.tolist())
print("ReLU 后:", relu(x).tolist(), " (负数被截断为0)")
print("作用：没有非线性，多层线性层会塌缩成一层；激活函数让网络能拟合复杂函数")
print("gpt.py 用途：前馈网络 FeedFoward 中间的非线性")

# ---------------------------------------------------------------
title("6. nn.Sequential —— 顺序容器：把多个模块串成一条流水线")
# gpt.py: self.net = nn.Sequential(nn.Linear(...), nn.ReLU(), nn.Linear(...), nn.Dropout(...))
#         self.blocks = nn.Sequential(*[Block(...) for _ in range(n_layer)])
net = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 4),
)
x = torch.randn(2, 4)
print("输入形状:", tuple(x.shape), "-> 输出形状:", tuple(net(x).shape))
print("调用 net(x) 会自动依次执行里面每个模块：Linear -> ReLU -> Linear")
print("好处：不用手写多次调用；层与层顺序衔接")
print("gpt.py 用途：FeedFoward 内部、以及堆叠 n_layer 个 Block")

# ---------------------------------------------------------------
title("7. nn.ModuleList —— 模块列表：装一组模块，可像列表一样遍历")
# gpt.py: self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
heads = nn.ModuleList([nn.Linear(4, 2) for _ in range(3)])   # 模拟 3 个「头」
x = torch.randn(1, 4)
outs = [h(x) for h in heads]                                 # 遍历、各自前向
print("ModuleList 里模块个数:", len(heads))
print("对每个模块分别前向，再拼接:", tuple(torch.cat(outs, dim=-1).shape), "(3 个 (1,2) 拼成 (1,6))")
print("和普通 list 的区别：ModuleList 里的模块会被正确注册")
print("  -> 参数能被训练、能随 model.to(device) 迁移；普通 list 不行(易踩坑)")
print("gpt.py 用途：MultiHeadAttention 里存放多个 Head")

# ==== APPEND_MARKER2 ====

# ---------------------------------------------------------------
title("8. F.softmax / F.cross_entropy —— 常用函数(functional，非模块)")
# gpt.py: wei = F.softmax(wei, dim=-1)   /   loss = F.cross_entropy(logits, targets)
scores = torch.tensor([2.0, 1.0, 0.1])
print("F.softmax：把一组分数变成「和为1」的概率分布")
print("  输入分数:", scores.tolist())
print("  softmax :", F.softmax(scores, dim=-1).tolist(), " 和=", F.softmax(scores, dim=-1).sum().item())

logits = torch.tensor([[2.0, 0.5, 0.1]])   # 模型对 3 个类别的打分(1个样本)
target = torch.tensor([0])                 # 正确答案是第 0 类
print("\nF.cross_entropy：衡量「预测分布」和「正确答案」的差距(越小越准)")
print("  预测正确类时 loss:", round(F.cross_entropy(logits, target).item(), 4))
print("  若正确答案改成第2类，loss:", round(F.cross_entropy(logits, torch.tensor([2])).item(), 4), "(明显更大)")
print("gpt.py 用途：softmax 算注意力权重/采样概率；cross_entropy 算训练损失")
print("注意：F.xxx 是「函数」，直接调用即可；无参数、无需在 __init__ 里创建实例")

# ---------------------------------------------------------------
title("速查表：模块 -> 作用 -> 在 gpt.py 的位置")
print("""
  nn.Embedding    id/位置 -> 向量(查表)      token/位置嵌入表
  nn.Linear       向量维度投影(矩阵乘)        q/k/v、前馈、lm_head
  nn.LayerNorm    逐向量归一化，稳定训练       每个子层前、ln_f
  nn.Dropout      随机置零，防过拟合           注意力/投影/前馈后
  nn.ReLU         非线性激活                  FeedFoward 中间
  nn.Sequential   顺序串联多个模块             FeedFoward、堆叠 Block
  nn.ModuleList   存一组模块并可遍历           多个 Head
  F.softmax       分数 -> 概率分布            注意力权重、生成采样
  F.cross_entropy 预测与答案的差距(损失)       训练 loss

记忆主线：Embedding(进) -> [Linear/LayerNorm/Dropout/ReLU 组成的 Block] -> Linear(出) -> softmax/cross_entropy
  容器类(Sequential/ModuleList)负责「组织」这些模块，functional(F.xxx)是随手调用的「函数」。
""")


