"""
learn_topk.py —— 用几个小例子理解 torch.topk

torch.topk(input, k, dim=-1, largest=True, sorted=True)
    从张量里取「最大的 k 个」元素，返回 (values, indices)：
        values  = 那 k 个最大的值
        indices = 它们在原张量里的下标位置
    largest=False 则取最小的 k 个。

运行：python learn_topk.py
"""

import torch
import torch.nn.functional as F

print("=" * 60)
print("例1：一维张量，取最大的 2 个")
print("=" * 60)
x = torch.tensor([0.60, 0.22, 0.13, 0.05])
v, i = torch.topk(x, 2)
print("输入 x =", x.tolist())
print("values(最大的2个值) =", v.tolist())   # [0.60, 0.22]
print("indices(它们的位置) =", i.tolist())   # [0, 1]
print("→ 结论：第0个(0.60)和第1个(0.22)最大\n")

print("=" * 60)
print("例2：largest=False 取最小的 2 个")
print("=" * 60)
v, i = torch.topk(x, 2, largest=False)
print("最小的2个值 =", v.tolist(), " 位置 =", i.tolist())   # [0.05,0.13] [3,2]
print()

print("=" * 60)
print("例3：topk(k=1) 约等于 argmax，但还会给出值")
print("=" * 60)
v, i = torch.topk(x, 1)
print("topk 值 =", v.tolist(), " 索引 =", i.tolist())
print("argmax 索引 =", torch.argmax(x).item(), "  ← 只给索引，不给值\n")

print("=" * 60)
print("例4：二维张量，dim=-1 对『每一行』各自取 top-2")
print("=" * 60)
probs = torch.tensor([[0.60, 0.22, 0.13, 0.05],
                      [0.10, 0.15, 0.70, 0.05],
                      [0.30, 0.25, 0.20, 0.25]])
topv, topi = torch.topk(probs, 2, dim=-1)
print("probs =\n", probs)
print("每行 top-2 的值 topv =\n", topv)
print("每行 top-2 的编号 topi =\n", topi)
print("→ 每行独立取：第0行选[0,1]，第1行选[2,1]，第2行选[0,1 或 3]\n")
print("=" * 60)
print("例5：模拟 MoE 路由 —— topk 的真实用途")
print("=" * 60)
# 假设 3 个 token、4 个专家，n_embd=8，用一个随机 gate 打分
torch.manual_seed(0)
N, n_embd, n_experts, moe_topk = 3, 8, 4, 2
x = torch.randn(N, n_embd)                 # 3 个 token 的向量
gate = torch.nn.Linear(n_embd, n_experts, bias=False)

probs = F.softmax(gate(x), dim=-1)         # (N,4) 每个 token 对各专家的概率
topv, topi = torch.topk(probs, moe_topk, dim=-1)
print("路由概率 probs =\n", probs.round(decimals=3))
print("选中专家编号 topi =\n", topi, "  ← 每个 token 走这 2 个专家")
print("对应权重 topv =\n", topv.round(decimals=3))

# 关键后续：对选中的 k 个权重重新归一化（和=1），再加权
topv = topv / topv.sum(dim=-1, keepdim=True)
print("归一化后的权重 =\n", topv.round(decimals=3), "  ← 每行加起来=1，用于加权求和")
print()

print("=" * 60)
print("小结")
print("=" * 60)
print("""topk 做两件事：
  1) 挑出最大的 k 个 -> 实现 MoE 的『稀疏』：N 个专家里只用 k 个
  2) 同时给出 值(topv, 当权重) 和 索引(topi, 定走哪个专家)
dim=-1 表示对每一行(每个 token)独立地取 top-k。""")

print("\n" + "=" * 60)
print("例6：.any() 的 dim=0 vs dim=-1 —— 看清『消掉哪一维』")
print("=" * 60)
# 复用 MoE 场景：sel 标记"哪些 token 的哪个槽选了专家 e"
sel = torch.tensor([[False, True],      # token0
                    [False, True],      # token1
                    [False, False]])    # token2
print("sel (3 token × 2 槽) =\n", sel)
print("\n.any() 是逻辑『或』：一行/一列里有一个 True 就 True\n")

print("dim=0  → 消掉『行(token)』维，纵向压，每『列(槽)』一个结果：")
print("  sel.any(dim=0) =", sel.any(dim=0).tolist(), " 形状", tuple(sel.any(dim=0).shape))
print("  含义：第0槽/第1槽 在所有token里有没有人选 e → 没用，且长度=槽数2\n")

print("dim=-1 → 消掉『列(槽)』维，横向压，每『行(token)』一个结果：")
print("  sel.any(dim=-1) =", sel.any(dim=-1).tolist(), " 形状", tuple(sel.any(dim=-1).shape))
print("  含义：每个token是否用到专家 e → 正确，长度=token数3，能当 x[tok] 索引\n")

print("口诀：dim=几就压扁第几维。dim=0消行→每列一个；dim=-1消列→每行一个。")
print("要『每个token一个结论』→ 保留token维(行)、消槽维(列) → 用 dim=-1。")
