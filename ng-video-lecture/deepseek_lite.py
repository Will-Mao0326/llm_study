"""
deepseek_lite.py —— 在 moe_gpt.py 基础上，换上 DeepSeek 风格的几个关键组件（教学玩具版）。

目的：对照 moe_gpt.py，直观看到 DeepSeek 相对"朴素 Transformer+MoE"升级了哪些地方。
仍是字符级、单卡、可直接跑；每个 DeepSeek 组件都用【DS】标注，并说明它替换了什么。

======================= moe_gpt.py  →  deepseek_lite.py =======================
1. 归一化：  LayerNorm            → 【DS】RMSNorm（只按均方根缩放，更简更稳，去掉减均值）
2. 位置编码：可学习绝对位置嵌入     → 【DS】RoPE 旋转位置编码（相对位置、利于长度外推）
3. 注意力：  普通多头自注意力       → 【DS】MLA 多头潜在注意力（把 K/V 压到低秩 latent，省 KV cache）
4. 前馈激活：ReLU 的升维-降维 FFN  → 【DS】SwiGLU（门控：silu(gate)*up 再降维）
5. MoE：    纯 top-k 路由专家      → 【DS】共享专家(常驻) + 路由专家(top-k)  (DeepSeek-MoE)
6. 训练目标：只预测下一个 token     → 【DS】额外加 MTP 头，预测"下下个"token（多 token 预测）

注意：这只是**原理级**玩具，规模/工程/后训练与真 DeepSeek 差几个数量级（见我们聊过的差异）。
=============================================================================
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================ 超参数 ============================
batch_size = 32              # 一次并行处理多少条序列(B)
block_size = 128             # 上下文最大长度(T)
max_iters = 2000             # 总训练迭代次数
eval_interval = 100          # 每隔多少步评估一次
learning_rate = 3e-4         # 学习率
device = 'cuda' if torch.cuda.is_available() else 'cpu'   # 有 GPU 用 GPU
eval_iters = 50              # 评估时取多少批求平均
n_embd = 384                 # token 向量维度(C)
n_head = 6                   # 注意力头数
head_dim = n_embd // n_head   # 64；RoPE 要求是偶数
n_layer = 6                  # Block 层数
dropout = 0.0                 # DeepSeek 预训练不用 dropout
# ---- 【DS】MLA：K/V 的低秩压缩维度（真 DeepSeek 里缓存的就是这个 latent，而非完整 K/V）----
kv_lora_rank = 64
# ---- 【DS】MoE：共享专家 + 路由专家 ----
n_routed_experts = 4   # 路由专家数（top-k 选）
n_shared_experts = 1   # 共享专家数（所有 token 都过，学"公共知识"）
moe_topk = 2           # 每个 token 走几个路由专家
aux_loss_coef = 0.01   # 负载均衡损失权重
# ---- 【DS】MTP：多 token 预测的损失权重 ----
mtp_weight = 0.3
# ------------

torch.manual_seed(1337)   # 固定随机种子，保证每次运行结果可复现
# ===================== 数据加载（与 moe_gpt.py 一致）=====================
with open('input.txt', 'r', encoding='utf-8') as f:   # 打开训练语料文件
    text = f.read()                                    # 一次性读入全部文本（字符串）

chars = sorted(list(set(text)))                        # set 去重取出所有不同字符，排序成固定词表
vocab_size = len(chars)                                # 词表大小 = 不同字符数（字符级，约 65）
stoi = { ch:i for i,ch in enumerate(chars) }           # 字符→整数 的映射表（编码用）
itos = { i:ch for i,ch in enumerate(chars) }           # 整数→字符 的映射表（解码用）
encode = lambda s: [stoi[c] for c in s]                # 编码器：字符串 → 整数列表
decode = lambda l: ''.join([itos[i] for i in l])       # 解码器：整数列表 → 字符串

data = torch.tensor(encode(text), dtype=torch.long)    # 整篇语料编码成一维 long 张量
n = int(0.9*len(data))                                 # 取前 90% 作训练集的分界点
train_data = data[:n]                                  # 训练集
val_data = data[n:]                                    # 验证集（评估泛化、看过拟合）

def get_batch(split):                                  # 随机采样一个训练/验证批次
    data = train_data if split == 'train' else val_data   # 按 split 选用哪份数据
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))  # 随机起点；-1 给 MTP 留出"下下个"token
    x = torch.stack([data[i:i+block_size] for i in ix])        # (B,T) 输入序列
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])    # (B,T) 目标=输入右移一位（下一个 token）
    x, y = x.to(device), y.to(device)                  # 搬到 GPU/CPU
    return x, y

@torch.no_grad()                                       # 评估不需要梯度，关闭以省显存、加速
def estimate_loss():                                   # 多批求平均，得到更稳的 loss 估计
    out = {}
    model.eval()                                       # 切评估模式（dropout 等关闭）
    for split in ['train', 'val']:                     # 分别评估训练集和验证集
        losses = torch.zeros(eval_iters)               # 存 eval_iters 次的 loss
        for k in range(eval_iters):
            X, Y = get_batch(split)                    # 取一批
            logits, loss = model(X, Y)                 # 前向算 loss
            losses[k] = loss.item()                    # 记录标量 loss
        out[split] = losses.mean()                     # 该 split 的平均 loss
    model.train()                                      # 切回训练模式
    return out

# ===================== 【DS】① RMSNorm（替换 LayerNorm）=====================
# 直接用 PyTorch 官方 nn.RMSNorm（torch>=2.4 内置，有优化 kernel、更快）。
# 等价于：x / sqrt(mean(x^2)+eps) * weight(γ)，不减均值、无 bias(β)。
# 用法见下方 Block / DeepSeekLite 里的 nn.RMSNorm(n_embd)。

# ===================== 【DS】② RoPE 旋转位置编码（替换位置嵌入表）=====================
def precompute_rope(dim, max_len, base=10000.0):
    # 为每个位置、每对维度预计算旋转角的 cos/sin
    theta = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))  # (dim/2,) 每对维度的旋转频率，维度越高频率越低
    t = torch.arange(max_len).float()                                # (max_len,) 位置索引 0,1,2,...
    freqs = torch.outer(t, theta)                                    # (max_len, dim/2) 外积=每个位置×每个频率的角度
    return freqs.cos(), freqs.sin()                                  # 预存角度的 cos、sin，前向直接查

def apply_rope(x, cos, sin):
    # x: (B, n_head, T, head_dim)；把相邻两维看成复数，按位置旋转——实现"相对位置"
    T = x.shape[-2]                                 # 当前序列长度
    x1, x2 = x[..., 0::2], x[..., 1::2]          # 偶/奇维拆开 (…, head_dim/2)，组成"复数"的实部/虚部
    c = cos[:T].view(1, 1, T, -1)                   # 取前 T 个位置的 cos，reshape 成可广播形状
    s = sin[:T].view(1, 1, T, -1)                   # 同理 sin
    xr1 = x1 * c - x2 * s                          # 复数旋转的实部：x1·cos - x2·sin
    xr2 = x1 * s + x2 * c                          # 复数旋转的虚部：x1·sin + x2·cos
    return torch.stack([xr1, xr2], dim=-1).flatten(-2)  # 交错拼回 (…, head_dim)，恢复原排列
# ===================== 【DS】③ MLA 多头潜在注意力（替换普通多头注意力）=====================
class MLA(nn.Module):
    """ 多头潜在注意力：K/V 不直接从 x 投影，而是先压到一个低秩 latent(c_kv)，再上投影出 K/V。
    真 DeepSeek 推理时只缓存 c_kv(维度 kv_lora_rank)，而非完整多头 K/V → 大幅省 KV cache 显存。 """
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(n_embd, n_head * head_dim, bias=False)      # query 全投影
        self.wkv_down = nn.Linear(n_embd, kv_lora_rank, bias=False)     # 【关键】K/V 压到低秩 latent
        self.wk_up = nn.Linear(kv_lora_rank, n_head * head_dim, bias=False)  # 从 latent 还原 K
        self.wv_up = nn.Linear(kv_lora_rank, n_head * head_dim, bias=False)  # 从 latent 还原 V
        self.wo = nn.Linear(n_head * head_dim, n_embd, bias=False)      # 输出投影
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, cos, sin):
        B, T, C = x.shape                                              # 批、序列长、通道
        q = self.wq(x).view(B, T, n_head, head_dim).transpose(1, 2)    # 投影出 query 并拆成多头 (B,H,T,hd)
        c_kv = self.wkv_down(x)                                         # (B,T,r) ← 低秩压缩表示，真DS推理只缓存这个
        k = self.wk_up(c_kv).view(B, T, n_head, head_dim).transpose(1, 2)   # 从 latent 上投影出 K 并拆多头
        v = self.wv_up(c_kv).view(B, T, n_head, head_dim).transpose(1, 2)   # 从 latent 上投影出 V 并拆多头
        q = apply_rope(q, cos, sin)                                    # 【DS】给 q 注入 RoPE 位置信息
        k = apply_rope(k, cos, sin)                                    # 【DS】给 k 注入 RoPE 位置信息
        att = (q @ k.transpose(-2, -1)) * head_dim ** -0.5             # 缩放点积注意力分数 (B,H,T,T)
        att = att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # 因果掩码：未来位置置 -inf
        att = F.softmax(att, dim=-1)                                   # 归一化成注意力权重
        out = att @ v                                                  # 加权求和 value → (B,H,T,hd)
        out = out.transpose(1, 2).reshape(B, T, n_head * head_dim)     # 合并多头 → (B,T,H*hd)
        return self.wo(out)                                            # 输出投影回 n_embd

# ===================== 【DS】④ SwiGLU 专家（替换 ReLU 的 FFN）=====================
class Expert(nn.Module):
    """ SwiGLU 前馈：两路投影，一路做门(silu)、一路做值，相乘后降维。比 ReLU 版表达更强。 """
    def __init__(self, n_embd, hidden):
        super().__init__()
        self.w_gate = nn.Linear(n_embd, hidden, bias=False)   # 门控分支：升维
        self.w_up = nn.Linear(n_embd, hidden, bias=False)     # 值分支：升维
        self.w_down = nn.Linear(hidden, n_embd, bias=False)   # 降维回 n_embd

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))      # silu(gate) ⊙ up → down
# ===================== 【DS】⑤ MoE：共享专家 + 路由专家（DeepSeek-MoE 风格）=====================
class MoE(nn.Module):
    """ 相比 moe_gpt.py 的纯路由 MoE，这里多了「共享专家」：
    - 共享专家(n_shared)：所有 token 都过，负责"公共知识"，不参与路由；
    - 路由专家(n_routed)：路由器选 top-k，负责"专精分工"。
    两者相加。专家内部用 SwiGLU。 """
    def __init__(self):
        super().__init__()
        hidden = 4 * n_embd                                                    # 专家内部隐藏维(升维倍数)
        self.gate = nn.Linear(n_embd, n_routed_experts, bias=False)            # 路由器：给每个 token 对各路由专家打分
        self.routed = nn.ModuleList([Expert(n_embd, hidden) for _ in range(n_routed_experts)])  # 路由专家
        self.shared = nn.ModuleList([Expert(n_embd, hidden) for _ in range(n_shared_experts)])  # 共享专家

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(-1, C)                                   # (N, C) 压平成 token 列表，逐 token 处理
        out = torch.zeros_like(x)                              # 输出累加器
        for se in self.shared:                                 # 共享专家：所有 token 都过（公共知识）
            out = out + se(x)
        probs = F.softmax(self.gate(x), dim=-1)                # (N, 路由专家数) 路由概率
        topv, topi = torch.topk(probs, moe_topk, dim=-1)       # 选 top-k：topv 权重值、topi 专家编号
        topv = topv / (topv.sum(dim=-1, keepdim=True) + 1e-9)  # 对选中的 k 个权重重新归一化(和=1)
        for e in range(n_routed_experts):                      # 路由专家：只处理选了它的 token
            sel = (topi == e)                                  # (N,k) 哪些 token 的哪个槽选了专家 e
            tok = sel.any(dim=-1)                              # (N,) 该 token 是否用到专家 e
            if tok.any():                                      # 有 token 用才算
                w = (topv * sel).sum(dim=-1)[tok].unsqueeze(-1)  # 取出这些 token 给 e 的权重 (n,1)
                out[tok] += self.routed[e](x[tok]) * w         # 稀疏计算+加权累加
        # 负载均衡 aux（只针对路由专家，共享专家不路由不需要）
        f = torch.stack([(topi == e).any(dim=-1).float().mean() for e in range(n_routed_experts)]).detach()  # 实际负载比例(detach)
        P = probs.mean(dim=0)                                  # 平均路由概率(带梯度)
        aux = n_routed_experts * (f * P).sum()                 # 负载越不均衡该值越大
        return out.reshape(B, T, C), aux                       # 还原形状并返回 (输出, aux)

class Block(nn.Module):
    """ 一个 Block：RMSNorm + MLA 注意力，RMSNorm + MoE(含共享专家)，都走残差。 """
    def __init__(self):
        super().__init__()
        self.ln1 = nn.RMSNorm(n_embd, eps=1e-6)     # 注意力前的归一化(pre-norm)，用官方 RMSNorm
        self.attn = MLA()              # MLA 注意力子层
        self.ln2 = nn.RMSNorm(n_embd, eps=1e-6)     # MoE 前的归一化
        self.moe = MoE()               # MoE 前馈子层

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)   # 残差 + 注意力
        ff_out, aux = self.moe(self.ln2(x))        # MoE 返回 (输出, aux)
        x = x + ff_out                             # 残差 + 前馈
        return x, aux                              # 把 aux 透传给上层累加
class DeepSeekLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)   # 词嵌入表：id→向量
        # 【DS】没有位置嵌入表了——位置信息由 MLA 里的 RoPE 提供
        self.blocks = nn.ModuleList([Block() for _ in range(n_layer)])  # 堆叠 n_layer 个 Block
        self.ln_f = nn.RMSNorm(n_embd, eps=1e-6)                        # 最后的归一化(官方 RMSNorm)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)   # 预测"下一个"token
        # 【DS】⑥ MTP：额外一个头，预测"下下个"token
        self.mtp_head = nn.Linear(n_embd, vocab_size, bias=False)
        cos, sin = precompute_rope(head_dim, block_size)                # 预计算 RoPE 的 cos/sin
        self.register_buffer('rope_cos', cos)                           # 注册为常量 buffer(随设备搬、不训练)
        self.register_buffer('rope_sin', sin)
        self.apply(self._init_weights)                                  # 递归初始化所有子模块权重

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):                              # 线性层
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)   # 权重正态初始化
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)                      # bias 置零
        elif isinstance(module, nn.Embedding):                         # 嵌入层
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape                                               # 批、序列长
        x = self.token_embedding_table(idx)        # (B,T,C)，不再加位置嵌入
        cos, sin = self.rope_cos, self.rope_sin                        # 取 RoPE 表
        aux_total = 0.0                                                # 累加各层负载均衡损失
        for block in self.blocks:                                      # 逐层前向
            x, aux = block(x, cos, sin)
            aux_total = aux_total + aux
        x = self.ln_f(x)                                               # 收尾归一化
        logits = self.lm_head(x)                    # (B,T,V) 下一个 token

        if targets is None:                                            # 生成阶段：不算 loss
            loss = None
        else:
            V = logits.shape[-1]                                       # 词表大小
            main_loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))   # 主损失：预测下一个token
            # 【DS】MTP：用位置 t 的表示预测 t+2 的 token（targets 再左移一位）
            mtp_logits = self.mtp_head(x)[:, :-1, :]           # 位置 0..T-2 的"下下个"预测
            mtp_target = targets[:, 1:]                        # 这些位置的"下下个"token(=targets左移一位)
            mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, V), mtp_target.reshape(-1))  # MTP 损失
            loss = main_loss + aux_loss_coef * aux_total + mtp_weight * mtp_loss  # 三项加权求和

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):                                # 自回归逐 token 生成
            idx_cond = idx[:, -block_size:]                            # 只保留最近 block_size 个 token
            logits, _ = self(idx_cond)              # 生成只用 lm_head(下一个)，MTP 头不参与
            logits = logits[:, -1, :]                                 # 取最后一个位置的预测 (B,V)
            probs = F.softmax(logits, dim=-1)                         # 转概率
            idx_next = torch.multinomial(probs, num_samples=1)        # 按概率采样下一个 token
            idx = torch.cat((idx, idx_next), dim=1)                   # 拼到序列末尾
        return idx
# ============================ 训练 ============================
model = DeepSeekLite()                                                 # 实例化模型
m = model.to(device)                                                   # 搬到 GPU/CPU
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters (总参数，含共享+路由专家)')  # 打印参数量(M)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)    # AdamW 优化器

for iter in range(max_iters):                                          # 训练主循环
    if iter % eval_interval == 0 or iter == max_iters - 1:             # 周期性(及最后一步)评估
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')                                        # 取一个训练批次
    logits, loss = model(xb, yb)                                       # 前向算 loss
    optimizer.zero_grad(set_to_none=True)                              # 清梯度
    loss.backward()                                                    # 反向传播
    optimizer.step()                                                   # 更新参数

# ============================ 生成 ============================
context = torch.zeros((1, 1), dtype=torch.long, device=device)         # 用 id=0 的单 token 作起始上下文
print(decode(m.generate(context, max_new_tokens=300)[0].tolist()))     # 生成 300 字符并解码打印
