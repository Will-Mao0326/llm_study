"""
learn_sparse_attention.py —— 理解稀疏注意力线：attention sink / StreamingLLM / NSA

要解决的痛点：全注意力的计算/显存随序列长度 N 平方增长(O(N^2))，长文吃不消。
思路：让每个 query 只看一部分 key(稀疏)，而不是全部。不同方案区别在"看哪部分"。

对照周报：StreamingLLM(attention sink, Xiao 2023) / DeepSeek NSA(2025)。
运行：python learn_sparse_attention.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)

def show_mask(m, title):
    print(f"\n{title}  (行=query位置, 列=key位置, 1=能看到)")
    for row in m.int().tolist():
        print("  " + " ".join(str(x) for x in row))

def causal_mask(N):
    return torch.tril(torch.ones(N, N))

def window_mask(N, w):
    # 滑动窗口：每个 query 只看最近 w 个(含自己)
    m = torch.zeros(N, N)
    for i in range(N):
        for j in range(max(0, i - w + 1), i + 1):
            m[i, j] = 1
    return m

def streaming_mask(N, sink, w):
    # StreamingLLM：最近 w 个窗口 + 永远保留最前面 sink 个"汇聚点"token
    m = window_mask(N, w)
    for i in range(N):
        for j in range(min(sink, i + 1)):
            m[i, j] = 1
    return m * torch.tril(torch.ones(N, N))
def nsa_like_mask(N, block, recent_blocks=1):
    # NSA 思想(极简版)：按块切分，每个 query 看 ①第一个块(全局/压缩) ②自己所在块(局部) ③最近几个块
    m = torch.zeros(N, N)
    for i in range(N):
        bi = i // block
        for j in range(i + 1):
            bj = j // block
            if bj == 0 or bj == bi or (bi - bj) <= recent_blocks:
                m[i, j] = 1
    return m

print("=" * 60)
print("例1：四种注意力的 mask 对比 (N=12)")
print("=" * 60)
N = 12
show_mask(causal_mask(N), "① 全注意力(causal)：能看到所有历史")
show_mask(window_mask(N, 4), "② 滑动窗口(w=4)：只看最近4个")
show_mask(streaming_mask(N, 2, 4), "③ StreamingLLM(sink=2,w=4)：最近4 + 永远保留最前2")
show_mask(nsa_like_mask(N, 4, 1), "④ NSA式块稀疏(block=4)：首块+本块+最近块")

print("\n" + "=" * 60)
print("例2：稀疏能省多少？——每个 query 平均看多少 key (N=1024)")
print("=" * 60)
N = 1024
for name, m in [("全注意力", causal_mask(N)),
                ("滑动窗口(w=128)", window_mask(N, 128)),
                ("StreamingLLM(sink=4,w=128)", streaming_mask(N, 4, 128)),
                ("NSA式(block=128)", nsa_like_mask(N, 128, 1))]:
    avg = m.sum(dim=1).mean().item()
    print(f"  {name:30s} 平均每个query看 {avg:7.1f} 个key  (占全量 {avg/((N+1)/2)*100:5.1f}%)")
print("→ 稀疏方案把 O(N²) 降到接近 O(N·窗口)，长文才跑得动")
print("\n" + "=" * 60)
print("例3：为什么会有 attention sink(注意力汇聚点)？")
print("=" * 60)
N = 8
q = torch.randn(N, 4); k = torch.randn(N, 4)
logits = (q @ k.T) / 2.0
logits = logits.masked_fill(causal_mask(N) == 0, float('-inf'))
attn = F.softmax(logits, dim=-1)                 # 每个query对各key的注意力权重
received = attn.sum(dim=0)                         # 每个key"收到"的总注意力(被多少query关注)
print("每个 key 位置收到的总注意力：")
for i, r in enumerate(received.tolist()):
    print(f"  位置{i}: {'█'*int(r*4)} {r:.2f}")
print("""→ 位置0(最前)收到的注意力最高——因为它在【所有】query的因果视野里，
   被 N 个 query 都能看到，天然成为"汇聚点(sink)"。
   softmax 要求权重和=1，模型常把"没什么要关注"的余量倒给最前的 token。""")

print("\n" + "=" * 60)
print("StreamingLLM 的关键洞察 & NSA 的区别")
print("=" * 60)
print("""StreamingLLM: 纯滑动窗口会【丢掉最前的 sink token】→ 模型崩溃(ppl暴涨)。
  修法：窗口 + 永远保留最前几个 sink token(例③) → 长文流式生成稳定，几乎零成本。
  它是【推理技巧】，不改训练、不改结构。

DeepSeek NSA(Native Sparse Attention): 把稀疏做进【训练】(原生稀疏)，而非事后省。
  三条支路：压缩(粗看全局) + 选择(挑重要块精看) + 滑窗(保局部)，且稀疏模式可学习、
  对硬件友好。是"训练即稀疏"，比 StreamingLLM 这种推理补丁更彻底。""")
