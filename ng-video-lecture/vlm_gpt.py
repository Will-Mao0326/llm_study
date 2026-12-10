"""
vlm_gpt.py —— 在 gpt.py(字符级 GPT)基础上，加一个"视觉前端"做成能看图的 VLM(多模态 GPT)。

和 gpt.py 的唯一结构差别：多了一个 PatchEmbedding，把图像切块→投影成"图像 token"，
然后和文本 token【拼成一条序列】送进【同一个】Transformer。其余注意力/Block 完全照搬 gpt.py。

玩具任务(自给自足,不依赖外部数据)：看一张"纯色图"，生成它的中文描述，如 "这是红色"。
  - 图像 = 8x8 的格子，数值由类别(红/绿/蓝/黄)决定(+噪声)；
  - 文本 = 该图的描述 "这是X色"(4 个字)；
  - 训练：序列 = [4个图像token] + [4个文本token]，预测文本 token(看图说话 = image captioning)。

★ 文本 vs 图像 训练的关键区别(脚本末尾有详解)：
  图像 token 只当【输入/条件】，【不参与 loss】(它不在词表里、没有"下一个图像token"可预测)；
  只有文本 token 参与交叉熵 loss。所以 targets 里图像位置全用 -100 忽略掉。
运行：python vlm_gpt.py
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================ 超参数 ============================
batch_size = 32
block_size = 16          # 序列最大长度(图像token + 文本token，这里 4+4=8，留余量 16)
max_iters = 1500
eval_interval = 300
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_embd = 64
n_head = 4
n_layer = 3
dropout = 0.1
IMG = 8                  # 图像边长 8x8
patch = 4                # patch 大小 4x4 → 每张图 (8/4)^2 = 4 个 patch → 4 个图像 token
n_patches = (IMG // patch) ** 2
torch.manual_seed(1337)

# ============================ 合成多模态数据 ============================
words = ['红', '绿', '蓝', '黄']          # 4 个类别
n_classes = len(words)
def caption(c): return f"这是{words[c]}色"   # 该类别的文本描述(4 个字)

# 从所有描述里建字符词表
all_text = ''.join(caption(c) for c in range(n_classes))
chars = sorted(list(set(all_text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

def make_image(c):
    # 类别 c 决定图像的"底色"数值，加噪声模拟真实图像的随机性
    return torch.full((IMG, IMG), float(c)) + torch.randn(IMG, IMG) * 0.3

def get_batch():
    cls = torch.randint(0, n_classes, (batch_size,))
    images = torch.stack([make_image(c.item()) for c in cls])                 # (B, 8, 8)
    texts = torch.stack([torch.tensor(encode(caption(c.item()))) for c in cls])  # (B, 4)
    T = texts.shape[1]; P = n_patches; L = P + T
    # targets 对齐：位置 P-1(最后一个图像token)预测文本第0字，之后依次预测下一字；
    # 其余(图像 token 的前几个位置、以及最后一个文本位置)全设 -100 → 不算 loss。
    targets = torch.full((batch_size, L), -100, dtype=torch.long)
    targets[:, P-1:P-1+T] = texts
    return images.to(device), texts.to(device), targets.to(device)

# ============================ 视觉前端(VLM 相比 gpt.py 新增的唯一模块) ============================
class PatchEmbedding(nn.Module):
    """把图像切成 patch,每个 patch 拉平后线性投影成一个'图像 token'(维度=n_embd)。"""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(patch * patch, n_embd)   # patch 像素数 → 词向量维度

    def forward(self, img):                              # img: (B, IMG, IMG)
        B = img.shape[0]
        # 用 unfold 把 (B,8,8) 切成 (B, 2,2, 4,4) 的小块,再拉平成 (B, 4, 16)
        x = img.unfold(1, patch, patch).unfold(2, patch, patch)   # (B, 2, 2, 4, 4)
        x = x.contiguous().view(B, n_patches, patch * patch)      # (B, 4, 16)
        return self.proj(x)                                       # (B, 4, n_embd) 4 个图像 token

# ============================ 以下注意力/Block 完全照搬 gpt.py ============================
class Head(nn.Module):
    """单个自注意力头:带因果掩码(只能看左边),图+文整条序列共用同一套注意力。"""
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)      # 把每个 token 投影成 key
        self.query = nn.Linear(n_embd, head_size, bias=False)    # 投影成 query
        self.value = nn.Linear(n_embd, head_size, bias=False)    # 投影成 value
        # 下三角矩阵:注册为 buffer(非参数,不训练),用来做因果掩码
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x); q = self.query(x)                       # (B,T,head_size)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5        # 注意力分数,除 √d 缩放防止方差过大
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # 掩掉未来位置 → 下步 softmax 后变 0
        wei = F.softmax(wei, dim=-1)                             # 归一化成注意力权重
        wei = self.dropout(wei)
        return wei @ self.value(x)                               # 用权重对 value 加权求和 → (B,T,head_size)

class MultiHeadAttention(nn.Module):
    """多头:并行跑多个 Head,拼接后再投影回 n_embd 维。"""
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)     # 拼接后的维度映射回 n_embd
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)      # 各头输出在特征维拼接
        return self.dropout(self.proj(out))

class FeedFoward(nn.Module):
    """逐位置前馈网络:先升维 4 倍做非线性变换,再降回原维度。"""
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4*n_embd), nn.ReLU(),   # 升维 + 激活
                                 nn.Linear(4*n_embd, n_embd), nn.Dropout(dropout))  # 降回原维度
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    """一个 Transformer Block:自注意力 + 前馈,各带残差连接和 Pre-LN。"""
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head                             # 每个头分到的维度
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd); self.ln2 = nn.LayerNorm(n_embd)  # 两个 LayerNorm
    def forward(self, x):
        x = x + self.sa(self.ln1(x))                             # 残差:先 LN 再注意力(Pre-LN 结构)
        x = x + self.ffwd(self.ln2(x))                           # 残差:先 LN 再前馈
        return x

# ============================ VLM 主体 ============================
class VLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbedding()                       # ← 新增:视觉前端
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)   # 文本 token 嵌入
        self.position_embedding_table = nn.Embedding(block_size, n_embd)# 位置嵌入(覆盖 图+文 整条序列)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)              # 输出头:只预测文本词表

    def forward(self, images, idx, targets=None):
        B = images.shape[0]
        img_emb = self.patch_embed(images)                        # (B, P, C) 图像 token
        if idx is not None and idx.numel() > 0:
            tok_emb = self.token_embedding_table(idx)             # (B, T, C) 文本 token
            x = torch.cat([img_emb, tok_emb], dim=1)              # ★ 拼成一条序列 [图 | 文]
        else:
            x = img_emb                                           # 生成时起步只有图像
        L = x.shape[1]
        x = x + self.position_embedding_table(torch.arange(L, device=device))
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)                                  # (B, L, vocab)
        loss = None
        if targets is not None:
            # ★ 关键:targets 里图像位置是 -100 → 交叉熵 ignore_index 自动跳过,图像 token 不参与 loss
            loss = F.cross_entropy(logits.view(B*L, -1), targets.view(B*L), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, images, max_new_tokens):
        idx = torch.zeros((images.shape[0], 0), dtype=torch.long, device=device)  # 空文本起步,只给图
        for _ in range(max_new_tokens):
            logits, _ = self(images, idx)                         # 看图(+已生成文本)
            logits = logits[:, -1, :]                             # 取最后一位预测下一个字
            probs = F.softmax(logits, dim=-1)                     # 转成概率分布
            nxt = torch.multinomial(probs, 1)                     # 按概率采样一个字
            idx = torch.cat([idx, nxt], dim=1)                    # 追加到已生成序列,下一轮继续
        return idx

# ============================ 训练 ============================
model = VLM().to(device)
print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')   # 打印参数量(百万)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
for it in range(max_iters):
    if it % eval_interval == 0 or it == max_iters - 1:            # 每隔一段评估一次
        model.eval()
        with torch.no_grad():
            ls = []
            for _ in range(20):                                  # 多取几个 batch 求平均,降低噪声
                im, tx, tg = get_batch()
                ls.append(model(im, tx, tg)[1])
            losses = torch.stack(ls)
        print(f"step {it}: loss {losses.mean():.4f}")
        model.train()
    images, texts, targets = get_batch()                         # 取一个训练 batch
    _, loss = model(images, texts, targets)
    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()  # 清梯度→反传→更新

# ============================ 测试:给新图,让模型"看图说话" ============================
print("\n==== 看图说话测试(每类随机生成一张新图) ====")
model.eval()
for c in range(n_classes):
    img = make_image(c).unsqueeze(0).to(device)
    out = model.generate(img, max_new_tokens=4)[0].tolist()
    print(f"真实类别='{words[c]}'  →  模型描述='{decode(out)}'")

# ----------------- 占位PLACEHOLDER3 -----------------
print("""
================================================================
文本 训练 vs 图像 训练 的区别(核心)
================================================================
【相同点】主干完全一样:都切成 token → 加位置 → 过同一个 Transformer → 交叉熵。
          图像只是多了一个"切块投影成 token"的前端,进了序列后和文本 token 一视同仁。

【区别1：token 怎么来】
  文本:离散 id → nn.Embedding 查表得到向量(可逆,每个 id 对应确定向量)。
  图像:连续像素 → 切 patch → nn.Linear 投影成向量(ViT 式,本脚本用单层 Linear 简化)。
       所以模型多一个"视觉前端",文本只需查表。

【区别2：要不要算 loss(最重要)】
  文本 token:要预测"下一个 token",【参与交叉熵 loss】——这是学习信号来源。
  图像 token:只当【输入/条件】,【不参与 loss】。因为:
     ① 图像 token 不在词表里,没有"正确的下一个图像 token"可当标签;
     ② 任务是"看图→说话",图是条件、文字才是要预测的产物。
  实现上就是 targets 里图像位置填 -100,被 ignore_index 跳过(见 get_batch)。
  → 这就是为什么 VLM 常说"图像端是理解(encode),文本端才是生成(decode+算loss)"。

【区别3：序列里的角色】
  图像 token 永远在前面当"前缀上下文"(prefix),文本在后面自回归生成;
  注意力让文本 token 能"回看"图像 token → 这就是"看图说话"发生的地方。

【区别4(延伸,本脚本未做)】
  真实 VLM:视觉前端是预训练好的 ViT,常先冻结只训投影层(对齐图文),再放开微调;
  图像 token 数量大(高清图几百~上千个)→ 很吃上下文,所以要降分辨率/zoom_in(接周报多模)。
================================================================""")
