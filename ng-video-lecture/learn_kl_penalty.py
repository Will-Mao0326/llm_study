"""
learn_kl_penalty.py —— 理解 RL 里的 KL 惩罚(为什么 GRPO/PPO 都要加它)

接 learn_grpo.py。那里我们看到纯 GRPO 会"赢家通吃"——概率全塌缩到一个动作(7)。
真实 RL 都会加一个【KL 惩罚】：loss = 策略梯度项 + β·KL(π ‖ π_ref)
  作用：拉住当前策略 π 别偏离初始参考策略 π_ref(通常是 SFT 模型)太远。
  好处：防止训崩/遗忘/过度塌缩，保留多样性，稳住训练。

对照周报：RL 训练(slime)里稳定性手段之一；'热启(SFT)模型'就是 π_ref 的来源。
运行：python learn_kl_penalty.py
"""

import torch
import torch.nn.functional as F

def reward_fn(a):
    r = 1.0 if a >= 7 else 0.0
    if a == 0:
        r -= 0.2
    return r

def train(beta, steps=200, G=16, lr=0.5, seed=0):
    torch.manual_seed(seed)
    logits = torch.zeros(10, requires_grad=True)       # 策略
    ref = F.softmax(torch.zeros(10), dim=-1)           # 参考策略 π_ref(这里=初始均匀)
    opt = torch.optim.SGD([logits], lr=lr)
    for _ in range(steps):
        probs = F.softmax(logits, dim=-1)
        actions = torch.multinomial(probs, G, replacement=True)
        rewards = torch.tensor([reward_fn(a.item()) for a in actions])
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        logp = torch.log_softmax(logits, dim=-1)[actions]
        pg_loss = -(adv * logp).mean()                 # 策略梯度项(和 learn_grpo 一样)
        # KL(π ‖ π_ref) = Σ π·(logπ − logπ_ref)
        kl = (probs * (torch.log_softmax(logits, dim=-1) - ref.log())).sum()
        loss = pg_loss + beta * kl                     # 【关键】加 KL 惩罚
        opt.zero_grad(); loss.backward(); opt.step()
    return F.softmax(logits, dim=-1).detach(), kl.item()
print("=" * 64)
print("不同 KL 系数 β 下，训练后的策略分布(动作7/8/9是高reward)")
print("=" * 64)
print(f"{'β(KL系数)':>12}  策略分布 P(0..9)")
for beta in [0.0, 0.05, 0.2, 1.0]:
    p, _ = train(beta)
    dist = " ".join(f"{p[i]:.2f}" for i in range(10))
    print(f"{beta:>12.2f}  [{dist}]  P(≥7)={p[7:].sum():.2f}")
print("""
观察：
- β=0(无KL,=纯GRPO)：几乎全塌缩到单个动作(7≈0.98)，8/9 被挤没 → '赢家通吃'。
- β 增大：策略被 KL 拉回参考(均匀)方向，7/8/9 更均衡、也不会把其它压到死0。
- β 太大(1.0)：KL 主导，策略几乎不动、学不到高 reward → 又回到接近均匀。
→ β 是个权衡旋钮：太小会塌缩/训崩，太大学不动。实际 RL 要调到'能提升又不跑飞'。""")

print("\n" + "=" * 64)
print("KL 惩罚到底在防什么")
print("=" * 64)
print("""1. 防塌缩/多样性丢失：没 KL 时策略爱走极端(全押一个动作)，KL 拉住它保留分布。
2. 防'训崩/遗忘'：RL 只优化 reward，可能把 SFT 学到的通用能力(语法/格式/其它技能)
   冲掉。KL(π‖π_ref) 把策略锚在 SFT 模型附近,'只在原能力基础上微调着提升'。
3. 防 reward hacking 跑飞：模型可能钻 reward 空子生成怪东西,KL 限制它别离正常分布太远。

π_ref 从哪来：通常就是【RL 之前的 SFT/热启模型】——这解释了周报'热启后再RL'的意义:
  SFT 先给一个靠谱的 π_ref，RL 再在它附近用 reward 试错提升,KL 保证不偏离这个靠谱基座。""")

print("\n" + "=" * 64)
print("完整 GRPO loss 的全貌(对照 learn_grpo 的最简版)")
print("=" * 64)
print("""learn_grpo.py(最简)：   loss = -(advantage · logp)
真实 GRPO(加固后)：     loss = -(advantage · ratio).clip(1±ε)  +  β·KL(π ‖ π_ref)
                              └── 重要性采样比+裁剪(数据可复用) ┘   └ KL 惩罚(本文件) ┘
你现在把这两块(advantage 在 learn_grpo、KL 在这里)拼起来,就是工业级 GRPO 的主体了。""")
