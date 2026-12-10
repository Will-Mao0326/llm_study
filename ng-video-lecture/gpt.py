"""
一个字符级 GPT 语言模型（改编自 Karpathy 的 nanoGPT / ng-video-lecture）。

整体流程：
  1. 读取 input.txt（莎士比亚文本），按字符建立词表并编码成整数序列；
  2. 划分训练集 / 验证集，用滑动窗口随机采样出 (x, y) 训练批次；
  3. 搭建一个仅含 Decoder 的 Transformer（多头自注意力 + 前馈网络 + 残差 + LayerNorm）；
  4. 用 AdamW 训练，周期性在训练/验证集上评估 loss；
  5. 训练完成后从空上下文自回归地生成新文本。

新同学重点关注：Head（单头自注意力）、Block（一个 Transformer 层）、
GPTLanguageModel.forward（前向 + loss）与 generate（自回归采样）。
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================ 超参数 ============================
# 这些常量控制模型规模与训练过程，是理解全局的入口。
batch_size = 64 # 一次并行处理多少条独立序列（batch 维度 B）
block_size = 256 # 上下文最大长度，即预测时能看到的历史 token 数（时间维度 T）
max_iters = 5000 # 总训练迭代次数
eval_interval = 500 # 每隔多少步在训练/验证集上评估一次 loss
learning_rate = 3e-4 # 学习率
device = 'cuda' if torch.cuda.is_available() else 'cpu' # 有 GPU 就用 GPU，否则用 CPU
eval_iters = 200 # 评估时取多少个批次求平均，减小 loss 估计的噪声
n_embd = 384 # 每个 token 的嵌入向量维度（通道数 C）
n_head = 6 # 多头注意力的头数；每个头维度 = n_embd / n_head = 64
n_layer = 6 # 堆叠的 Transformer Block 层数
dropout = 0.2 # dropout 比例，用于正则化、缓解过拟合
# ------------

torch.manual_seed(1337) # 固定随机种子，保证结果可复现

# 训练语料：由 sft_100.jsonl 展平对话内容得到的中文文本（约 2000 万字，词表约 5540）。
# 原始英文 input.txt 仍保留在同目录，想切回去把文件名改成 'input.txt' 即可。
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('corpus_zh.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 取出文本中出现过的所有不同字符，作为词表
chars = sorted(list(set(text)))
vocab_size = len(chars) # 词表大小（本例约 65，即字符种类数）
# 建立「字符 <-> 整数」的双向映射
stoi = { ch:i for i,ch in enumerate(chars) } # string to int
itos = { i:ch for i,ch in enumerate(chars) } # int to string
encode = lambda s: [stoi[c] for c in s] # 编码器：字符串 -> 整数列表
decode = lambda l: ''.join([itos[i] for i in l]) # 解码器：整数列表 -> 字符串

# 划分训练集与验证集
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # 前 90% 作训练集，后 10% 作验证集
train_data = data[:n]
val_data = data[n:]

# 数据加载：从数据中随机采样一个批次
def get_batch(split):
    # 生成一个 (x, y) 小批次：x 是输入序列，y 是「向右错一位」的目标序列
    data = train_data if split == 'train' else val_data
    # 随机取 batch_size 个起始位置
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])     # (B, T) 输入
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # (B, T) 目标：每个位置预测的是下一个字符
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad() # 评估阶段不需要梯度，关闭以省显存、提速
def estimate_loss():
    # 分别在训练集和验证集上多次采样、求平均 loss，得到更稳定的估计
    out = {}
    model.eval() # 切到评估模式（关闭 dropout 等）
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # 评估完切回训练模式
    return out

class Head(nn.Module):
    """ 单头自注意力（self-attention），是 Transformer 的核心 """

    def __init__(self, head_size):
        super().__init__()
        # key / query / value 三个线性投影；无 bias
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # tril 是下三角矩阵，用作因果掩码；register_buffer 表示它是常量、不参与训练
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 输入尺寸 (batch B, time T, channels C)
        # 输出尺寸 (batch B, time T, head size)
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # 计算注意力分数（相似度）：q 与 k 点积，再按 sqrt(hs) 缩放，避免数值过大
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        # 因果掩码：让每个位置只能看到自己及之前的 token（未来位置置为 -inf）
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # 归一化成概率权重 (B, T, T)
        wei = self.dropout(wei)
        # 用注意力权重对 value 做加权求和，得到每个位置融合了上下文的新表示
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ 多头自注意力：多个 Head 并行，从不同子空间捕捉信息后拼接 """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) # 创建 num_heads 个并行的 Head，用 ModuleList 装好让参数被正确注册
        self.proj = nn.Linear(head_size * num_heads, n_embd) # 拼接后再线性投影回 n_embd
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # 沿通道维拼接各头输出
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ 逐位置前馈网络：一个线性层 + 非线性激活，负责“思考/计算” """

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

class Block(nn.Module):
    """ 一个 Transformer Block：先“通信”（注意力）再“计算”（前馈） """

    def __init__(self, n_embd, n_head):
        # n_embd: 嵌入维度；n_head: 注意力头数
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size) # 自注意力子层
        self.ffwd = FeedFoward(n_embd)                  # 前馈子层
        self.ln1 = nn.LayerNorm(n_embd)                 # 两个 LayerNorm
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # 残差连接 + 前置 LayerNorm（pre-norm），有助于深层网络稳定训练
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # token 嵌入表：把字符 id 映射成向量
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # 位置嵌入表：给每个位置一个可学习的向量，让模型感知顺序
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # 堆叠 n_layer 个 Transformer Block
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # 最后的 LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size) # 输出头：映射到词表大小，得到每个字符的分数

        # 权重初始化（原版 GPT 视频未覆盖，但对训练稳定很重要）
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

        # idx 和 targets 都是 (B,T) 的整数张量
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 词嵌入
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C) 位置嵌入
        x = tok_emb + pos_emb # (B,T,C) 词义 + 位置信息相加
        x = self.blocks(x) # (B,T,C) 经过多层 Transformer
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size) 每个位置对下一个字符的打分

        if targets is None:
            # 只做前向（如生成阶段），不算 loss
            loss = None
        else:
            # 训练阶段：把 (B,T) 展平成 (B*T)，用交叉熵计算预测与真实下一字符的差距
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx 是当前上下文 (B, T)，逐个 token 自回归生成
        for _ in range(max_new_tokens):
            # 只保留最后 block_size 个 token，避免超出位置嵌入范围
            idx_cond = idx[:, -block_size:]
            # 前向得到预测
            logits, loss = self(idx_cond)
            # 只关注最后一个时间步的输出（用来预测下一个字符）
            logits = logits[:, -1, :] # (B, C)
            # softmax 转成概率分布
            probs = F.softmax(logits, dim=-1) # (B, C)
            # 按概率采样一个字符（而非取最大，保留多样性）
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # 把采样到的字符拼到序列末尾，作为下一步的输入
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

# ============================ 训练 ============================
model = GPTLanguageModel()
m = model.to(device) # 把模型搬到 GPU/CPU
# 打印参数量（单位：百万 M）
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# 创建 AdamW 优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # 每隔 eval_interval 步（以及最后一步）评估一次训练/验证 loss
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 采样一个训练批次
    xb, yb = get_batch('train')

    # 前向算 loss -> 清空梯度 -> 反向传播 -> 更新参数
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ============================ 生成 ============================
# 用一个全 0 的起始上下文（对应换行符 id），让模型生成 500 个字符
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
# 想生成更长文本并存文件，可打开下面这行：
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))
