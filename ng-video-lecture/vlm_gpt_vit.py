"""
vlm_gpt_vit.py —— vlm_gpt.py 的「ViT + aligner 分离版」。

vlm_gpt.py 里用【一层 Linear】同时干了"看图"和"对齐"两件事(玩具简化)。
这个版本把它拆成真实 VLM 的两级独立模块：
  ① ViT(视觉编码器)：像素 → 视觉特征。多层【双向】Transformer(无因果掩码,patch 之间互相看)。
  ② Aligner(对齐器)：视觉特征 → LLM 词向量空间。小 MLP(真实 VLM 如 LLaVA 就是 2 层 MLP)。
  ③ LLM(语言模型)：图像token + 文本token → 自回归生成。多层【因果】Transformer(有掩码)。
数据流：像素 → [ViT] → 视觉特征(vit_dim) → [Aligner] → 图像token(n_embd) → 拼文本 → [LLM] → 描述

★ 想换成真实预训练 ViT(本机 HF 被墙暂不可用,联网后可替换 ViT 类)：
    from transformers import CLIPVisionModel
    self.vit = CLIPVisionModel.from_pretrained('openai/clip-vit-base-patch32')   # 然后冻结
  或  import timm; self.vit = timm.create_model('vit_base_patch16_224', pretrained=True)
  真实里 ViT 冻结、只训 Aligner(设 FREEZE_VIT=True 可演示这个机制)。

运行：python vlm_gpt_vit.py
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

batch_size = 32
max_iters = 1500
eval_interval = 300
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG, patch = 8, 4
n_patches = (IMG // patch) ** 2
vit_dim = 48          # ← ViT 自己的特征维度(刻意 != n_embd,凸显 aligner 要做维度/空间变换)
vit_layers = 2        # ViT 的 Transformer 层数
n_embd = 64           # LLM 的词向量维度
n_head = 4
n_layer = 3           # LLM 层数
dropout = 0.1
FREEZE_VIT = False    # True=冻结ViT只训aligner(真实对齐阶段);本玩具ViT也是随机的,默认一起训
torch.manual_seed(1337)

# ---------------- 合成数据(同 vlm_gpt.py:4 种纯色图 → "这是X色") ----------------
words = ['红', '绿', '蓝', '黄']; n_classes = len(words)
def caption(c): return f"这是{words[c]}色"
all_text = ''.join(caption(c) for c in range(n_classes))
chars = sorted(list(set(all_text))); vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}; itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]; decode = lambda l: ''.join(itos[i] for i in l)
def make_image(c): return torch.full((IMG, IMG), float(c)) + torch.randn(IMG, IMG) * 0.3
def get_batch():
    cls = torch.randint(0, n_classes, (batch_size,))
    images = torch.stack([make_image(c.item()) for c in cls])
    texts = torch.stack([torch.tensor(encode(caption(c.item()))) for c in cls])
    T, P = texts.shape[1], n_patches; L = P + T
    targets = torch.full((batch_size, L), -100, dtype=torch.long)
    targets[:, P-1:P-1+T] = texts
    return images.to(device), texts.to(device), targets.to(device)

# ----------------- 占位PH1 -----------------
# ============ 通用注意力/Block(causal 开关:ViT 用双向 False, LLM 用因果 True) ============
class Attention(nn.Module):
    def __init__(self, dim, n_head, causal, max_len=64):
        super().__init__()
        self.n_head = n_head; self.causal = causal
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        if causal:
            self.register_buffer('tril', torch.tril(torch.ones(max_len, max_len)))
    def forward(self, x):
        B, T, C = x.shape; h = self.n_head; hs = C // h
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, h, hs).transpose(1, 2); k = k.view(B, T, h, hs).transpose(1, 2)
        v = v.view(B, T, h, hs).transpose(1, 2)
        wei = q @ k.transpose(-2, -1) * hs**-0.5
        if self.causal:                                   # ← LLM:只能看过去; ViT:不加掩码,全看
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        out = (wei @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)

class Block(nn.Module):
    def __init__(self, dim, n_head, causal):
        super().__init__()
        self.sa = Attention(dim, n_head, causal)
        self.ff = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.ln1 = nn.LayerNorm(dim); self.ln2 = nn.LayerNorm(dim)
    def forward(self, x):
        x = x + self.sa(self.ln1(x)); x = x + self.ff(self.ln2(x)); return x

# ============ ① ViT:像素 → 视觉特征(多层双向 Transformer) ============
class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(patch*patch, vit_dim)          # patch 像素 → vit_dim
        self.pos = nn.Embedding(n_patches, vit_dim)                # ViT 自己的位置编码
        self.blocks = nn.Sequential(*[Block(vit_dim, n_head, causal=False) for _ in range(vit_layers)])
        self.ln = nn.LayerNorm(vit_dim)
    def forward(self, img):                                         # (B,8,8) → (B,4,vit_dim)
        B = img.shape[0]
        x = img.unfold(1, patch, patch).unfold(2, patch, patch).contiguous().view(B, n_patches, patch*patch)
        x = self.patch_proj(x) + self.pos(torch.arange(n_patches, device=device))
        return self.ln(self.blocks(x))                             # 视觉特征(ViT 空间)

# ============ ② Aligner:视觉特征 → LLM 词向量空间(小 MLP,同 LLaVA) ============
class Aligner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vit_dim, n_embd), nn.GELU(), nn.Linear(n_embd, n_embd))
    def forward(self, feat): return self.net(feat)                 # (B,4,vit_dim) → (B,4,n_embd)

# ----------------- 占位PH2 -----------------
# ============ ③ VLM:ViT + Aligner + LLM 三级拼起来 ============
class VLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = ViT()                                           # ① 视觉编码器
        self.aligner = Aligner()                                   # ② 对齐器
        # ③ 以下是 LLM(因果 Transformer)
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(n_patches + 8, n_embd)
        self.llm = nn.Sequential(*[Block(n_embd, n_head, causal=True) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        if FREEZE_VIT:                                             # 真实对齐阶段:冻 ViT,只训 aligner(+LLM)
            for p in self.vit.parameters():
                p.requires_grad_(False)

    def forward(self, images, idx, targets=None):
        feat = self.vit(images)                                    # ① 像素 → 视觉特征 (B,4,vit_dim)
        img_emb = self.aligner(feat)                               # ② 视觉特征 → 图像token (B,4,n_embd)
        if idx is not None and idx.numel() > 0:
            x = torch.cat([img_emb, self.tok_emb(idx)], dim=1)     # ③ 拼文本
        else:
            x = img_emb
        L = x.shape[1]
        x = x + self.pos_emb(torch.arange(L, device=device))
        logits = self.lm_head(self.ln_f(self.llm(x)))
        loss = None
        if targets is not None:
            B = images.shape[0]
            loss = F.cross_entropy(logits.view(B*L, -1), targets.view(B*L), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, images, n_new):
        idx = torch.zeros((images.shape[0], 0), dtype=torch.long, device=device)
        for _ in range(n_new):
            logits, _ = self(images, idx)
            nxt = torch.multinomial(F.softmax(logits[:, -1, :], dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# ----------------- 占位PH3 -----------------
# ============ 训练 + 测试 ============
model = VLM().to(device)
n_vit = sum(p.numel() for p in model.vit.parameters())
n_ali = sum(p.numel() for p in model.aligner.parameters())
n_llm = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('vit.', 'aligner.')))
print(f"参数量: ViT={n_vit/1e3:.1f}K  Aligner={n_ali/1e3:.1f}K  LLM={n_llm/1e3:.1f}K  (FREEZE_VIT={FREEZE_VIT})")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
for it in range(max_iters):
    if it % eval_interval == 0 or it == max_iters - 1:
        model.eval()
        with torch.no_grad():
            ls = [model(*get_batch())[1] for _ in range(20)]
        print(f"step {it}: loss {torch.stack(ls).mean():.4f}")
        model.train()
    im, tx, tg = get_batch()
    _, loss = model(im, tx, tg)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

print("\n==== 看图说话测试 ====")
model.eval()
for c in range(n_classes):
    img = make_image(c).unsqueeze(0).to(device)
    print(f"真实='{words[c]}'  →  模型='{decode(model.generate(img, 4)[0].tolist())}'")

print("""
================================================================
和 vlm_gpt.py 的区别(ViT vs aligner 拆开了)
================================================================
vlm_gpt.py :  图 →【一层 Linear(既看图又对齐)】→ 图像token → LLM
本文件     :  图 →【ViT:多层双向Transformer,看图】→ 视觉特征(vit_dim=48)
                 →【Aligner:小MLP,翻译/对齐】→ 图像token(n_embd=64) → LLM(因果)
关键差异:
  - ViT 和 LLM 用的注意力不同:ViT【双向】(patch 互相看),LLM【因果】(只看过去);
  - ViT 输出维度(48) != LLM 维度(64),Aligner 专门做这个空间+维度的转换;
  - 真实里 ViT 是预训练好的大模型(CLIP/SigLIP)、常【冻结】,只训 Aligner(设 FREEZE_VIT=True 演示);
    本玩具没有预训练 ViT,所以默认一起从零训。想换真 ViT 见文件头注释(需联网)。""")
