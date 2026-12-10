"""
学习：loss = F.cross_entropy(logits, targets)  —— 交叉熵损失
对应 gpt.py 训练阶段：衡量「模型预测的下一个字符」和「真实下一个字符」的差距。

本文件讲清楚：
  1. cross_entropy 内部三步：logits -> softmax -> 取「正确类」概率的负对数；
  2. 预测越准 loss 越小，越离谱 loss 越大；
  3. 均匀乱猜时 loss ≈ ln(类别数)，正好解释 gpt.py 初始 loss ≈ ln(vocab_size)；
  4. 多个样本时自动求平均；
  5. 关键提醒：要传「原始 logits」，别自己先 softmax。

运行方式：
    python learn_cross_entropy.py
纯 CPU，小例子，逐步打印。
"""

import torch
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)

print("=" * 64)
print("一、场景：模型对 3 个类别打分(logits)，正确答案是第 0 类")
print("=" * 64)
logits = torch.tensor([[2.0, 1.0, 0.1]])   # (1,3)：1 个样本，3 个类别的原始分数
target = torch.tensor([0])                 # (1,)：正确类别是第 0 类
print("logits(原始分数，未归一化):", logits.tolist())
print("target(正确类别索引)      :", target.tolist())

loss = F.cross_entropy(logits, target)
print("\nF.cross_entropy 算出的 loss:", round(loss.item(), 4))

# ==== APPEND_MARKER ====

print("\n" + "=" * 64)
print("二、拆解内部三步，手动复现这个 loss")
print("=" * 64)
# 第1步：softmax 把分数变成概率
probs = F.softmax(logits, dim=-1)
print("① softmax(logits) = 概率分布:", probs.tolist(), " (和=1)")
# 第2步：取出「正确类」的概率
p_correct = probs[0, target.item()]
print(f"② 取正确类(第{target.item()}类)的概率: {p_correct.item():.4f}")
# 第3步：对它取负对数
manual = -torch.log(p_correct)
print(f"③ 取负对数 -log({p_correct.item():.4f}) = {manual.item():.4f}")
print("\n和 F.cross_entropy 结果一致:", torch.allclose(manual, loss, atol=1e-6))
print("""
=> 公式：cross_entropy = -log( softmax(logits)[正确类] )
   直觉：模型给「正确答案」的概率越高 -> -log 越小 -> loss 越小。
        （log(1)=0，所以概率=1 时 loss=0，即完全预测对了）
""")

print("=" * 64)
print("三、预测越准 loss 越小，越离谱 loss 越大")
print("=" * 64)
cases = {
    "非常自信且正确 [8,0,0] 答案0": (torch.tensor([[8.0, 0.0, 0.0]]), torch.tensor([0])),
    "略微倾向且正确 [2,1,0.1] 答案0": (torch.tensor([[2.0, 1.0, 0.1]]), torch.tensor([0])),
    "完全没主意   [1,1,1] 答案0": (torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([0])),
    "自信但答错   [8,0,0] 答案2": (torch.tensor([[8.0, 0.0, 0.0]]), torch.tensor([2])),
}
for name, (lg, tg) in cases.items():
    print(f"  {name:28s} -> loss = {F.cross_entropy(lg, tg).item():.4f}")
print("=> 自信答对 loss 极小；乱猜居中；自信答错 loss 巨大(惩罚最重)。")

# ==== APPEND_MARKER2 ====

print("\n" + "=" * 64)
print("四、均匀乱猜时 loss ≈ ln(类别数) —— 解释 gpt.py 的初始 loss")
print("=" * 64)
import math
for C in [3, 65, 5540]:
    logits_uniform = torch.zeros(1, C)          # 全 0 -> softmax 后每类概率都是 1/C
    loss_u = F.cross_entropy(logits_uniform, torch.tensor([0]))
    print(f"  类别数 C={C:5d}: 均匀乱猜 loss={loss_u.item():.4f},  ln(C)={math.log(C):.4f}  (相等)")
print("""
=> 模型刚初始化时(权重都是小随机数)，对每个字符的打分几乎相同 = 均匀分布，
   所以初始 loss ≈ ln(vocab_size)。
   我们的中文语料 vocab_size=5540，ln(5540)≈8.62，
   这正是训练日志里 step 0 的 loss≈8.71 的由来！训练就是把它从 8.6 往下降。
""")

print("=" * 64)
print("五、多个样本(batch)：自动对所有样本求平均")
print("=" * 64)
logits_b = torch.tensor([[2.0, 1.0, 0.1],    # 样本1，答案0
                         [0.5, 3.0, 0.2],    # 样本2，答案1
                         [1.0, 0.1, 4.0]])   # 样本3，答案2
targets_b = torch.tensor([0, 1, 2])
print("3 个样本的 logits 形状:", tuple(logits_b.shape), " targets:", targets_b.tolist())
each = [F.cross_entropy(logits_b[i:i+1], targets_b[i:i+1]).item() for i in range(3)]
print("每个样本各自的 loss:", [round(v,4) for v in each])
print("手动平均:", round(sum(each)/3, 4))
print("F.cross_entropy 整批结果:", round(F.cross_entropy(logits_b, targets_b).item(), 4), " (等于平均值)")

print("\n" + "=" * 64)
print("六、关键提醒 + 呼应 gpt.py")
print("=" * 64)
print("""
⚠️ 要传「原始 logits」，不要自己先 softmax！
   F.cross_entropy 内部已经包含了 softmax(准确说是 log_softmax)，
   如果你先 softmax 再传进去，等于做了两次，结果就错了。

对应 gpt.py 训练代码：
    logits = logits.view(B*T, C)     # (B,T,vocab) 压平成 (B*T, vocab)
    targets = targets.view(B*T)      # (B,T)      压平成 (B*T,)
    loss = F.cross_entropy(logits, targets)

含义：把「B 条序列 × 每条 T 个位置」看成 B*T 个独立的分类任务
     ——每个位置都在做「从 vocab 个字符里预测下一个字是哪个」，
     cross_entropy 一次性算出所有位置的平均损失。

一句话：cross_entropy = -log(正确类的预测概率)，对所有样本求平均；
       预测越准越小、越错越大；初始均匀乱猜时约等于 ln(vocab)。
""")

