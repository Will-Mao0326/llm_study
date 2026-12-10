"""
learn_dpo.py —— 理解 DPO(Direct Preference Optimization 直接偏好优化)

DPO 是 2026 和 GRPO 并列的两大后训练支柱之一。它和 GRPO 最大的不同：
  GRPO：在线 RL —— 要【采样一组回答】→ verifier【打分】→ 按 advantage 更新。贵，但能探索。
  DPO ：离线对齐 —— 直接用现成的【偏好对】(prompt, 更好的回答 y_w, 更差的回答 y_l)，
        一个 loss 把 y_w 概率推高、y_l 压低。【不采样、不打分、不训 reward model、不要 critic】，
        形式几乎和 SFT 一样是监督学习 → 便宜、稳，但天花板受限于偏好数据质量(不能探索新行为)。

DPO 的 loss(本脚本的灵魂)：
  对每个偏好对，定义"隐式奖励" r(y) = β·(logπ_θ(y) − logπ_ref(y))   ← 当前策略相对参考模型"偏好了多少"
  margin = r(y_w) − r(y_l)        ← 希望"更好的回答"隐式奖励高于"更差的回答"
  loss   = −log σ(margin)         ← 就是一个 logistic 回归:让 margin 越大越好
  (β 控制偏离参考模型的幅度,典型 0.1;σ 是 sigmoid;ref 是冻结的 SFT 模型)

对照周报:2026 典型 pipeline 是 SFT → DPO(对齐) → GRPO/DAPO(推理)。
运行:python learn_dpo.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)
beta = 0.5          # 偏离参考模型的强度(教学放大;真实常用 0.1)

# 玩具任务:从 0~9 生成一个数(当作单 token 回答)。偏好规则:数越大越"好"。
# 偏好数据=一堆 (chosen 更好, rejected 更差) 对。注意:DPO 只需要"谁比谁好",不需要具体分数!
pref_pairs = [(8, 2), (7, 0), (9, 3), (6, 1), (9, 4), (8, 5), (7, 2), (9, 0)]

def logp_of(logits, a):
    return F.log_softmax(logits, dim=-1)[a]      # 单 token 回答 a 的 log 概率

print("=" * 64)
print("例1：手算一个偏好对的 DPO loss(隐式奖励 + margin)")
print("=" * 64)
ref_logits = torch.zeros(10)                      # 参考模型(冻结):这里用均匀分布代表"SFT 起点"
policy_logits = torch.zeros(10, requires_grad=True)  # 策略:初始=参考(两者一样 → margin=0)
a_w, a_l = 8, 2                                    # 一个偏好对:8 比 2 好
r_w = beta * (logp_of(policy_logits, a_w) - logp_of(ref_logits, a_w))   # 隐式奖励 r(y_w)
r_l = beta * (logp_of(policy_logits, a_l) - logp_of(ref_logits, a_l))
margin = r_w - r_l
loss = -F.logsigmoid(margin)
print(f"chosen=8, rejected=2, beta={beta}")
print(f"隐式奖励 r(8)={r_w.item():.4f}, r(2)={r_l.item():.4f}, margin={margin.item():.4f}")
print(f"DPO loss = -log sigmoid(margin) = {loss.item():.4f}")
print("""→ 初始策略=参考模型,所以 r(8)=r(2)=0, margin=0, loss=-log(0.5)=0.693(最大熵状态)。
   训练就是要把 margin 推成正数(让 chosen 的隐式奖励高于 rejected),loss 随之下降。""")

print("\n" + "=" * 64)
print("例2：完整 DPO 训练循环——不采样、不打分，只用偏好对就把策略学好")
print("=" * 64)
ref = torch.zeros(10)                              # 冻结参考模型(全程不变)
logits = torch.zeros(10, requires_grad=True)        # 策略:从均匀开始
opt = torch.optim.SGD([logits], lr=2.0)

def show(tag):
    p = F.softmax(logits, dim=-1).detach()
    print(f"{tag}: " + " ".join(f"{i}:{p[i]:.2f}" for i in range(10)))

show("训练前")
for step in range(1, 301):
    loss = 0.0
    for a_w, a_l in pref_pairs:                     # 遍历偏好对(真实场景是一个 batch)
        r_w = beta * (logp_of(logits, a_w) - logp_of(ref, a_w))   # 隐式奖励之差
        r_l = beta * (logp_of(logits, a_l) - logp_of(ref, a_l))
        loss = loss - F.logsigmoid(r_w - r_l)       # DPO loss 累加:-log sigmoid(margin)
    loss = loss / len(pref_pairs)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 60 == 0:
        show(f"step{step:>4}")
show("训练后")
print("""→ 全程【没有 multinomial 采样、没有 reward_fn 调用】——这正是 DPO 和 GRPO 的根本区别。
   概率集中到 6/7/8/9(偏好数据里常当 chosen 的),0~4(常当 rejected 的)被压低。
   注意:它只学会了"偏好数据里出现过的高低关系",没探索过的 token(如从没进过对的)基本不动。""")

print("\n" + "=" * 64)
print("例3：DPO vs GRPO —— 同样'推高好的、压低坏的',为什么说是两种范式")
print("=" * 64)
print("""                    DPO(离线偏好)              GRPO(在线 RL)
数据               现成的 (y_w, y_l) 偏好对     模型【现场采样】一组回答
要不要模型生成?     不要(静态数据)               要(每步 rollout)
要不要 reward 打分? 不要(只需'谁比谁好')         要(verifier 给每条打分)
要不要额外模型?     1个冻结参考模型(算隐式奖励)   参考模型(KL)+旧策略(ratio)
loss               -log sigmoid(β·margin)       -(advantage·logp)+KL,带 clip
本质               把RL化成'监督分类'            真·试错,策略梯度
能探索新行为吗?     不能(天花板=偏好数据)        能(可超越示范,如 R1 长思维链)
贵不贵             便宜、稳                      贵、要调(熵坍塌/KL漂移等)
适合              主观对齐(有用性/风格/安全)     可验证任务(数学/代码/逻辑)

【联系】两者的"隐式奖励" r=β·log(π/π_ref) 其实同源:
  - GRPO 把 log(π/π_ref) 放进 KL 惩罚项,拉住策略别偏离参考;
  - DPO 把它当"奖励"直接做偏好排序。所以 DPO 常被说成"RLHF 的闭式解"。
【2026 实践】不是二选一:典型 pipeline = SFT → DPO(先便宜对齐) → GRPO/DAPO(再砸算力冲推理)。""")

print("\n" + "=" * 64)
print("一句话总结")
print("=" * 64)
print("""DPO = 用现成的偏好对,通过 loss=-log sigmoid(β[r(y_w)-r(y_l)]) 直接把"更好的回答"概率拉高、
"更差的"压低,其中隐式奖励 r=β·log(π_θ/π_ref)。它【不采样、不打分、不训 reward model】,
把对齐变成一次监督学习 → 便宜稳但不能探索。这正好和你学的 GRPO(在线试错、能探索)互补,
2026 主流 pipeline 两者都用。对你'数据策略'而言:DPO 的胜负手是【偏好对数据的质量和覆盖】。""")
