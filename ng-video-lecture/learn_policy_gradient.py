"""
learn_policy_gradient.py —— 理解"策略梯度 / score function"，以及训推不一致(TIM)下的 drift 和 Score Centering

这个脚本是为了看懂那篇 "Score Centering" 论文解读准备的地基。它只讲清三件事(全程数值验证)：
  1. score function 是什么，以及"on-policy 时 E[score]=0"(文档里'概率和=1,求导=0'那张图)。
  2. TIM(训推不一致)：采样器 q ≠ 策略 π 时，就算 reward 恒定，也会冒出一个不该有的梯度 → "drift(漂移项)"。
  3. Score Centering：从分数里减去"采样器下的期望分数"，精准把 drift 的 bias 去掉。

关键数学(本脚本的灵魂，softmax 的性质，精确成立)：
  对动作 a，score(a) = ∂logπ(a)/∂logits = onehot(a) − π     (每个动作一个"打分向量")
  → on-policy:  E_π[score] = Σ_a π(a)(onehot(a)−π) = π − π = 0      ← 没有偏差
  → TIM(采样器 q): E_q[score] = Σ_a q(a)(onehot(a)−π) = q − π ≠ 0    ← 这就是 drift(纯 bias)
  → Score Centering: 中心化分数 = score(a) − E_q[score] = onehot(a) − q
                     E_q[中心化分数] = q − q = 0                      ← drift 被消掉

对照文档：reward 恒=+1 的受控实验(Countdown)、"信号项+漂移项"的分解、"中心化后的分数=原始分数−采样器下的期望分数"。
运行：python learn_policy_gradient.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)
K = 5  # 动作空间大小(就当词表只有 5 个 token)

def onehot(a, k=K):
    v = torch.zeros(k); v[a] = 1.0; return v

print("=" * 64)
print("例1：score function + 'on-policy 时 E[score]=0'(策略梯度的地基)")
print("=" * 64)
pi = torch.tensor([0.10, 0.20, 0.40, 0.20, 0.10])   # 当前策略 π(5 个动作的概率)
print("策略 pi          :", [round(x,2) for x in pi.tolist()])
print("\n每个动作的 score 向量 = onehot(a) - pi :")
E_pi = torch.zeros(K)
for a in range(K):
    s = onehot(a) - pi
    E_pi += pi[a] * s                               # 按 pi 加权累加 → 求 E_pi[score]
    print(f"  a={a}: score={[round(x,2) for x in s.tolist()]}  (出现概率 pi={pi[a]:.2f})")
print("\nE_pi[score] = sum_a pi(a)*score(a) =", [round(x,4) for x in E_pi.tolist()])
print("""→ 恒等于 0 向量！这就是文档'概率和=1,求导=0'的意思：
   on-policy 下,若 reward 对所有动作都一样(常数 c),梯度 = c*E_pi[score] = c*0 = 0。
   也就是:reward 没差异 → 没有学习信号 → 模型不该动。这是'正确行为'。""")

print("\n" + "=" * 64)
print("例2：TIM(训推不一致)——采样器 q ≠ 策略 pi，就冒出 drift(漂移项)")
print("=" * 64)
q = torch.tensor([0.40, 0.30, 0.10, 0.10, 0.10])    # 采样器 q:和 pi 不同(模拟 vLLM/量化导致的分布偏差)
print("策略   pi        :", [round(x,2) for x in pi.tolist()])
print("采样器 q         :", [round(x,2) for x in q.tolist()], " (q != pi,这就是 TIM)")
E_q = torch.zeros(K)
for a in range(K):
    E_q += q[a] * (onehot(a) - pi)                  # 用 q 加权,但 score 还是对 pi 的 → E_q[score]
print("\nE_q[score] = sum_a q(a)*score(a) =", [round(x,4) for x in E_q.tolist()])
print("验证 E_q[score] 应 == q - pi    =", [round(x,4) for x in (q - pi).tolist()])
print("""→ 不再是 0 向量了！这就是 drift(漂移项,纯 bias)。
   注意:这里 reward 仍恒定(没有任何真实信号),按理梯度该是 0,但 TIM 硬生生造出一个非零梯度。""")

print("\n--- 把 drift 的危害跑出来:reward 恒=+1,只因 TIM 就让策略跑偏/崩溃 ---")
def train_const_reward(centering, steps=400, lr=0.2):
    logits = torch.zeros(K)                          # 策略从均匀分布开始
    for _ in range(steps):
        p = F.softmax(logits, dim=-1)
        acts = torch.multinomial(q, 32, replacement=True)   # 关键:从采样器 q 采样(不是从 p!)→ 制造 TIM
        g = torch.zeros(K)
        for a in acts.tolist():
            score = onehot(a) - p                    # 原始 score(对当前策略 p)
            if centering:
                score = score - (q - p)              # Score Centering:减去采样器下的期望分数 E_q[score]=q-p
            g += 1.0 * score                         # reward 恒=+1
        logits = logits + lr * g / len(acts)         # 梯度上升(最大化 reward*logp)
    return F.softmax(logits, dim=-1)

p_bad = train_const_reward(centering=False)
print("不做中心化,训练后策略 :", [round(x,2) for x in p_bad.tolist()])
print("  (本应保持均匀 0.2,却被 drift 拖向采样器 q=[0.4,0.3,...] → 这就是'训推不一致导致的崩溃')")

print("\n" + "=" * 64)
print("例3：Score Centering——减去'采样器下的期望分数',精准消掉 drift")
print("=" * 64)
print("中心化分数 = 原始score - E_q[score] = (onehot(a)-pi) - (q-pi) = onehot(a) - q")
E_q_centered = torch.zeros(K)
for a in range(K):
    centered = (onehot(a) - pi) - (q - pi)          # == onehot(a) - q
    E_q_centered += q[a] * centered
print("E_q[中心化分数] = sum_a q(a)*(onehot(a)-q) =", [round(x,4) for x in E_q_centered.tolist()])
print("→ 又回到 0 向量！drift 的 bias 被精准去掉(reward 恒定时梯度恢复为 0,策略不再乱动)。")

p_good = train_const_reward(centering=True)
print("\n做了中心化,训练后策略 :", [round(x,2) for x in p_good.tolist()])
print("  (稳稳保持均匀 0.2 附近 → reward 没信号就不动,这才是正确行为)")
print("""
→ 对照文档结论:'仅仅消除漂移项,不用任何重要性比率,就足以在严重量化下稳定训练'。
   你例2看到的 q-pi 就是文档说的 drift;例3的 onehot(a)-q 就是中心化后的分数。""")

print("\n" + "=" * 64)
print("一句话总结 & 连回那篇文档")
print("=" * 64)
print("""score(a)=onehot(a)-pi,它的期望在 on-policy 下恒为 0(=没信号就不该动);
TIM 下改用采样器 q 加权,期望变成 q-pi != 0,这个纯 bias 就是 drift(漂移项),
会把策略往采样器方向拖、再经'采样器=策略副本+周期同步'滚雪球 → RL 崩溃。
Score Centering = 把每个分数减去'采样器下的期望分数(q-pi)',让期望重新归零 → drift 消失。

还没在本脚本出现、但文档里有、值得接着补的:
  - 重要性采样 IS/TIS/MIS:就是你 rl_1.5b.py 里 ratio=pi_new/pi_old 的变体,严重滞后时和 SC 组合最好;
  - 把策略梯度看成 Cov(reward, score) 的'协方差视角'(文档的局限性那段);
  - 工程实现:rollout 只存 top-128 logprob,尾部用策略分布近似(因全词表期望恒为0,可反推尾部)。""")

