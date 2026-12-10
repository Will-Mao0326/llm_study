"""
一个字符级 MoE-GPT 语言模型（在同目录 gpt.py 的基础上，把前馈层换成混合专家 MoE）。

本文件的唯一目的：对照 gpt.py，说明「MoE」与「非 MoE(Dense)」的区别。
除了「前馈子层」这一处，其余（数据、注意力、嵌入、训练循环、生成）都和 gpt.py 一样。

======================= MoE 与非 MoE 的核心区别 =======================
非 MoE(Dense, 见 gpt.py)：每个 Block 里只有「一个」前馈网络 FeedFoward，
    所有 token 都走同一个 FFN。参数量 = 激活量（每个 token 用到全部参数）。

MoE(本文件)：每个 Block 里有「n_experts 个」前馈网络(专家) + 一个路由器 gate。
    路由器为每个 token 挑概率最高的 top-k 个专家，token 只走这 k 个专家。
    - 总参数 ≫ 单 token 激活参数（省算力：N 个专家只激活 k 个）。
    - 代价：更吃显存（N 份 FFN 都要存）、训练更不稳、需要「负载均衡辅助损失」
      防止路由器只偏爱少数专家而饿死其它专家。
    - 小规模实测 Dense 往往更优（每个专家见的数据少、欠训）；MoE 优势要大规模才显现。

代码上只改了三处（都用【MoE 区别】标注）：
    1. 新增 Expert / MoEFeedForward，替换原来的单个 FeedFoward；
    2. Block.forward 要把 MoE 产生的辅助损失 aux 往外传；
    3. GPTLanguageModel.forward 把各层 aux 累加后加进总 loss；
       且 blocks 由 nn.Sequential 改为 nn.ModuleList + 手动循环（因为要透传 aux）。
=====================================================================
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================ 超参数 ============================
batch_size = 64 # 一次并行处理多少条独立序列（batch 维度 B）
block_size = 256 # 上下文最大长度（时间维度 T）
max_iters = 5000 # 总训练迭代次数
eval_interval = 100 # 每隔多少步评估一次 loss
learning_rate = 3e-4 # 学习率
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200 # 评估时取多少个批次求平均
n_embd = 384 # 每个 token 的嵌入向量维度（通道数 C）
n_head = 6 # 多头注意力的头数
n_layer = 6 # 堆叠的 Transformer Block 层数
dropout = 0.2 # dropout 比例
# ---- 【MoE 区别】以下三个超参是 MoE 独有的，Dense 版 gpt.py 没有 ----
n_experts = 4        # 每个 Block 里的专家(FFN)个数；Dense 相当于只有 1 个专家
moe_topk = 2         # 每个 token 实际走几个专家（稀疏激活：只用 topk 个，不是全部）
aux_loss_coef = 0.01 # 负载均衡辅助损失的权重，防止路由器只偏爱少数专家
# ------------

torch.manual_seed(1337) # 固定随机种子，保证结果可复现
# ===================== 数据加载（与 gpt.py 完全一致）=====================
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ===================== 注意力部分（与 gpt.py 完全一致）=====================
class Head(nn.Module):
    """ 单头自注意力：MoE 不改注意力，这部分和 gpt.py 一模一样 """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    """ 多头自注意力：与 gpt.py 完全一致 """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
# ================= 【MoE 区别 ①】前馈子层：单个 FFN  ->  多专家 + 路由 =================
class Expert(nn.Module):
    """ 一个专家 = 一个普通前馈网络；这其实就是 gpt.py 里的 FeedFoward，一字未改。
    MoE 的「专家」并不神秘：就是把 Dense 版那唯一的 FFN，复制成 n_experts 份。 """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # 先升维到 4 倍
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), # 再降回原维度
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class MoEFeedForward(nn.Module):
    """ 混合专家前馈层：用它替换 gpt.py 中 Block 里的单个 FeedFoward。
    流程：路由器 gate 给每个 token 打分 -> 选 top-k 专家 -> 只走这 k 个 -> 加权求和。
    额外返回「负载均衡辅助损失 aux」。 """
    def __init__(self, n_embd):
        super().__init__()
        # 路由器：输入 token 向量，输出它对每个专家的亲和度分数（Dense 版没有这一层）
        self.gate = nn.Linear(n_embd, n_experts, bias=False)
        # n_experts 个独立专家，用 ModuleList 装好，参数才会被正确注册
        self.experts = nn.ModuleList([Expert(n_embd) for _ in range(n_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(-1, C)                              # (N, C)  N=B*T，逐 token 路由
        probs = F.softmax(self.gate(x), dim=-1)           # (N, E)  每个 token 对各专家的概率
        topv, topi = torch.topk(probs, moe_topk, dim=-1)  # 选概率最高的 top-k 个专家
        topv = topv / (topv.sum(dim=-1, keepdim=True) + 1e-9)  # 对这 k 个权重重新归一化(和=1)
        out = torch.zeros_like(x)
        for e in range(n_experts):                        # 逐专家：只处理「选了它」的那部分 token
            sel = (topi == e)                             # (N, k) 哪些 token 的哪个槽选了专家 e
            tok = sel.any(dim=-1)                         # (N,)   该 token 是否用到专家 e
            if tok.any():
                w = (topv * sel).sum(dim=-1)[tok].unsqueeze(-1)   # 取出这些 token 给 e 的权重
                out[tok] += self.experts[e](x[tok]) * w           # 稀疏计算：只喂选中的 token
        # 负载均衡辅助损失(Switch Transformer)：E * sum_e f_e * P_e
        #   f_e=专家 e 被选中的 token 比例(硬统计, detach)，P_e=专家 e 的平均路由概率(带梯度)
        #   负载越均衡该值越小；逼着路由器别只偏爱少数专家。Dense 版完全不需要这一项。
        f = torch.stack([(topi == e).any(dim=-1).float().mean() for e in range(n_experts)]).detach()
        P = probs.mean(dim=0)
        aux = n_experts * (f * P).sum()
        return out.reshape(B, T, C), aux                  # 注意：比 Dense 多返回一个 aux

class Block(nn.Module):
    """ 一个 Transformer Block：注意力子层不变，前馈子层换成 MoE """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = MoEFeedForward(n_embd)   # 【MoE 区别】原来是 FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        # 【MoE 区别②】前馈返回 (输出, aux)，要把 aux 透传出去（Dense 版只返回 x）
        ff_out, aux = self.ffwd(self.ln2(x))
        x = x + ff_out
        return x, aux
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # 【MoE 区别③-a】blocks 改用 ModuleList + 手动循环；不能再用 nn.Sequential，
        # 因为每个 Block 现在返回 (x, aux) 二元组，Sequential 只会把整个元组往下传、无法透传 aux。
        self.blocks = nn.ModuleList([Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        # 【MoE 区别③-b】逐层前向，并把每层的 aux 累加起来
        aux_total = 0.0
        for block in self.blocks:
            x, aux = block(x)
            aux_total = aux_total + aux
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
            # 【MoE 区别③-c】主损失(交叉熵) + 负载均衡辅助损失。Dense 版只有交叉熵这一项。
            loss = loss + aux_loss_coef * aux_total

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)   # 生成时 targets=None，aux 不参与、被忽略
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
# ============================ 训练（与 gpt.py 完全一致）============================
model = GPTLanguageModel()
m = model.to(device)
# 打印参数量：注意 MoE 的总参数量比 Dense 大很多（n_experts 份 FFN），
# 但每个 token 实际只激活其中 moe_topk 份，所以「算力」没按比例涨——这正是 MoE 的卖点。
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters (总参数，非激活参数)')

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ============================ 生成（与 gpt.py 完全一致）============================
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
