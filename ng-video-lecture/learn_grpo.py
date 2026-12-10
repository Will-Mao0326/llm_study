"""
learn_grpo.py —— 理解 RL 中的 GRPO(Group Relative Policy Optimization)

GRPO 是 DeepSeek 提出、现在 Agent/推理 RL 训练的主流算法(你们周报的 slime 训练就用它)。
核心一句话(对比它的前辈 PPO)：
  PPO 要额外训一个"价值网络(critic)"来估计基线 → 贵、难调。
  GRPO 不要 critic：对同一个 prompt【采样一组(group)】输出，直接用【组内平均】当基线，
       每个输出的 advantage = (它的reward − 组内均值) / 组内标准差。
       高于组平均的被鼓励(advantage>0)、低于的被抑制(advantage<0)。

对照周报：slime 在 Qwen3.5-9B 上做 RL、reward 设计(格式漂移/不交卷惩罚)、混训。
运行：python learn_grpo.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)

# 玩具任务：策略要从 0~9 里"生成"一个数。规则(当作 reward)：
#   生成 >=7 的数算"答对"得 1 分；生成 0 代表"没交卷"额外扣 0.2(模拟周报的不交卷惩罚)
def reward_fn(a):
    r = 1.0 if a >= 7 else 0.0
    if a == 0:
        r -= 0.2
    return r

print("=" * 60)
print("例1：手算一个 group 的 advantage(GRPO 的灵魂)")
print("=" * 60)
# 假设对某 prompt 采样了一组 8 个输出(这里直接给动作)
group = torch.tensor([7, 3, 9, 0, 8, 2, 5, 7])
rewards = torch.tensor([reward_fn(a.item()) for a in group])
mean, std = rewards.mean(), rewards.std()
adv = (rewards - mean) / (std + 1e-8)
print("采样的一组动作 :", group.tolist())
print("各自 reward    :", [round(r,2) for r in rewards.tolist()])
print(f"组内均值={mean:.3f}(当基线), 标准差={std:.3f}")
print("advantage      :", [round(a,2) for a in adv.tolist()])
print("""→ 规律：reward 高于组均值的动作 advantage>0(被鼓励)，低于的 advantage<0(被抑制)。
   不需要价值网络，用'组内平均'当基线——这就是 GRPO 比 PPO 省的地方。""")
print("\n" + "=" * 60)
print("例2：完整 GRPO 训练循环——策略从'均匀'学成'只生成高分动作'")
print("=" * 60)
logits = torch.zeros(10, requires_grad=True)   # 策略=softmax(logits)，初始均匀(每个数概率0.1)
opt = torch.optim.SGD([logits], lr=0.5)
G = 16                                           # 每步采样一组 16 个输出

def show_policy(tag):
    p = F.softmax(logits, dim=-1).detach()
    print(f"{tag}: " + " ".join(f"{i}:{p[i]:.2f}" for i in range(10)))

show_policy("训练前")
for step in range(1, 201):
    probs = F.softmax(logits, dim=-1)
    actions = torch.multinomial(probs, G, replacement=True)        # 采样一组
    rewards = torch.tensor([reward_fn(a.item()) for a in actions]) # 每个算 reward
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)       # 组内相对 advantage
    logp = torch.log_softmax(logits, dim=-1)[actions]              # 这些动作的 log 概率
    loss = -(adv * logp).mean()                                     # 策略梯度：adv>0 推高概率
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        show_policy(f"step{step:>4}")
show_policy("训练后")
print("""→ 概率逐步集中到 7/8/9(高 reward)，0(不交卷,被额外惩罚)被压到最低。
   注意：全程没有'标准答案'标签，模型只靠 reward 的相对高低自己摸索——这就是 RL 和 SFT 的根本区别。""")
print("\n" + "=" * 60)
print("例3：对照周报的 reward 设计 & 和 SFT 的区别")
print("=" * 60)
print("""【GRPO vs SFT】
  SFT：有标准答案(轨迹)，让模型【模仿】——loss=−log P(标准答案)。只能学"示范过的"。
  GRPO：没标准答案，让模型【试错】——采样一组→按 reward 相对高低调概率。能探索出示范外的更优解。
  周报里"混训 SFT+RL"或"热启(SFT)后再 RL"就是先模仿打底、再试错提升。

【周报真实 reward 设计，本质都是在 reward_fn 里加规则(你现在能看懂了)】
  - 格式解析失败的 turn 给 −0.15        → 相当于我们 reward_fn 里对"坏格式"扣分
  - 一条轨迹调用失败>3次直接 reward=0    → 硬性清零，别让坏轨迹带偏
  - reward≠0 但最后没交卷 reward −= 0.2  → 就是我们例子里 a==0 的 −0.2(不交卷惩罚)
  - 难度筛选让 bugfix/f2p 各占50%        → 保证一组内有正有负样本，advantage 才有区分度(否则组内全同→adv全0→没梯度)

【GRPO 的几个工程要点(周报会遇到)】
  - group 内要有 reward 差异，否则 advantage 全 0、这步白训(周报'梯度50/50'就是在治这个)。
  - 通常还会加一个 KL 惩罚，拉住策略别偏离初始(SFT)模型太远(本 demo 为简化省略)。
  - reward 来自 verifier(跑测试 F2P/P2P)或 rubric/LM-judge——这就接上了你要补的'评测栈'。""")

print("\n" + "=" * 60)
print("一句话总结")
print("=" * 60)
print("""GRPO = 对每个 prompt 采样一组输出，用【组内均值当基线】算 advantage(省掉 PPO 的价值网络)，
再用策略梯度把 advantage>0 的输出概率推高、<0 的压低。它靠 reward 试错(不靠标准答案)，
reward 设计(格式/交卷/难度筛选)决定学得好不好——这正是你'数据策略'能发力的地方。""")
