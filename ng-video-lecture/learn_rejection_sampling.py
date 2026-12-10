"""
learn_rejection_sampling.py —— 理解拒绝采样(Rejection Sampling)与 RFT

周报高频：'蒸馏强模型得 reward=1 的轨迹做 SFT'、'rejection sampling 留下能判优劣的轨迹'。
核心一句话：采样一堆输出 → 用 reward/verifier 打分 → 【只留下高分的】当训练数据。
    - 它是'用采样+筛选把一个弱策略的好输出挑出来'，本质是数据侧操作(正合你数据策略老本行)。
    - 配合 SFT 反复做 = RFT(Rejection sampling Fine-Tuning)：筛好的→SFT→策略变好→筛出更多好的。

对照：你造 Agent 数据时 '采样轨迹→verifier 判 F2P/P2P→留 reward=1 的→SFT' 就是这个。
运行：python learn_rejection_sampling.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)

# 同样的玩具任务：生成 0~9，>=7 算'答对'(reward=1)
def reward_fn(a):
    return 1.0 if a >= 7 else 0.0

print("=" * 60)
print("例1：拒绝采样 = 采样一批，只保留 reward=1 的")
print("=" * 60)
probs = torch.full((10,), 0.1)                 # 一个'平庸'的基础策略(均匀，命中率低)
N = 10000
samples = torch.multinomial(probs, N, replacement=True)
rewards = torch.tensor([reward_fn(a.item()) for a in samples])
kept = samples[rewards == 1.0]                 # 只留 reward=1 的(拒绝其余)
print(f"基础策略采样 {N} 个，命中(reward=1)的有 {len(kept)} 个")
print(f"接受率(acceptance rate) = {len(kept)/N*100:.1f}%  (≈3个高分动作/10)")
print(f"留下的动作都 >=7 吗: {(kept>=7).all().item()}  → 筛完的数据'纯度'100%")
print("→ 哪怕基础策略很平庸，靠'大量采样+筛选'也能攒出一批干净的高质量数据。")
print("\n" + "=" * 60)
print("例2：Best-of-N —— 采样越多，挑出的最优越好")
print("=" * 60)
# 一个更难的任务：reward = a/9(越大越好)，看'采 N 个取最好'的平均 reward 随 N 变化
def reward_soft(a): return a / 9.0
probs = torch.full((10,), 0.1)
for N in [1, 2, 4, 8, 16, 64]:
    trials = 2000
    best_rewards = []
    for _ in range(trials):
        s = torch.multinomial(probs, N, replacement=True)
        best_rewards.append(max(reward_soft(a.item()) for a in s))
    print(f"  Best-of-{N:>3}: 平均最优 reward = {sum(best_rewards)/trials:.3f}")
print("""→ 采样数 N 越大，'取最好那个'的期望质量越高(但算力也线性涨)。
   这就是推理时 best-of-n / 数据合成时'多采样再筛'的理论依据——拿算力换质量。""")

print("\n" + "=" * 60)
print("例3：RFT 循环 —— 筛好的→SFT→策略变好→接受率上升")
print("=" * 60)
logits = torch.zeros(10, requires_grad=True)   # 从均匀策略起步
opt = torch.optim.SGD([logits], lr=1.0)
for rnd in range(1, 7):
    with torch.no_grad():
        probs = F.softmax(logits, dim=-1)
        samples = torch.multinomial(probs, 2000, replacement=True)
        rewards = torch.tensor([reward_fn(a.item()) for a in samples])
        kept = samples[rewards == 1.0]                 # 拒绝采样：只留高分
    acc = len(kept) / 2000
    # 用筛出的高分样本做 SFT(最大化它们的概率)
    logp = torch.log_softmax(logits, dim=-1)[kept]
    loss = -logp.mean()
    opt.zero_grad(); loss.backward(); opt.step()
    p = F.softmax(logits, dim=-1).detach()
    print(f"第{rnd}轮: 接受率={acc*100:5.1f}%  |  P(≥7)={p[7:].sum():.2f}")
print("""→ 每轮:采样→只留reward=1→SFT模仿它们→策略更爱生成高分动作→下轮接受率更高。
   这正是周报'蒸馏强模型reward=1轨迹→SFT'的闭环(RFT)。它是 RL 的'轻量平替':
   不算 advantage、不做策略梯度，只用'筛选+模仿'也能把策略推向高 reward。""")

print("\n" + "=" * 60)
print("拒绝采样 vs GRPO(和 learn_grpo.py 对照)")
print("=" * 60)
print("""- 拒绝采样/RFT：只用【好样本】做 SFT 模仿，扔掉差样本。简单稳、无需 reward 连续值,
  但'差样本'的信息被浪费(没利用'差在哪')。周报里蒸馏+SFT 多走这条。
- GRPO：好坏样本【都用】——好的推高、差的压低(advantage)，信息利用更充分，但更难调。
- 常见组合:先 RFT/SFT 打底(便宜稳)，再 GRPO 精修(压榨上限)。周报'热启后再RL'即此。""")
