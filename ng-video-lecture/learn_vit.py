"""
learn_vit.py —— 一个最小但完整的 ViT(Vision Transformer) 图像分类器,看懂 ViT 本身。

对标 ViT 原论文《An Image is Worth 16x16 Words》(Google, 2020)。和 vlm_gpt_vit.py 里那个
"特征提取器 ViT"的区别:这里是【独立分类器】,带 [CLS] token + 分类头,干 ViT 最经典的活——图→类别。

玩具任务(需要真正"看图"):8x8 图,4 个象限之一有个亮块,判断亮块在【哪个象限】(4 分类)。
  用 patch=2 → 16 个 patch(每象限 4 个 patch),模型必须聚合 patch、定位亮块 → 才能分对。

ViT 五步(经典设计,代码里一一对应):
  ① 切 patch → 拉平                      ② 线性投影成 patch token
  ③ 前面加一个可学习的 [CLS] token       ④ 加位置编码 → 过多层【双向】Transformer
  ⑤ 取 [CLS] 的输出 → 分类头 → 类别打分   (CLS 像个"汇总代表",注意力里收集全图信息)
运行:python learn_vit.py
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG, patch = 8, 2
n_patches = (IMG // patch) ** 2          # (8/2)^2 = 16 个 patch
patch_dim = patch * patch                # 每个 patch 2x2=4 像素
dim = 32                                 # ViT 内部维度
n_head = 4
n_layer = 3
n_classes = 4                            # 4 个象限
batch_size = 64
max_iters = 1200
torch.manual_seed(0)

def make_image(q):
    """造一张图:第 q 个象限(0=左上,1=右上,2=左下,3=右下)放亮块,其余暗。"""
    img = torch.randn(IMG, IMG) * 0.3                 # 暗背景+噪声
    r, c = (q // 2) * 4, (q % 2) * 4                   # 象限左上角坐标
    img[r:r+4, c:c+4] += 3.0                           # 该象限整体变亮
    return img

def get_batch():
    labels = torch.randint(0, n_classes, (batch_size,))
    images = torch.stack([make_image(q.item()) for q in labels])
    return images.to(device), labels.to(device)

# ----------------- 占位PH1 -----------------
# ============ 双向注意力 Block(ViT 不加因果掩码,patch 之间互相看) ============
class Block(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(dim, dim*3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.ln1 = nn.LayerNorm(dim); self.ln2 = nn.LayerNorm(dim)
    def attn(self, x):
        B, T, C = x.shape; h = self.n_head; hs = C // h
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B,T,h,hs).transpose(1,2); k = k.view(B,T,h,hs).transpose(1,2); v = v.view(B,T,h,hs).transpose(1,2)
        wei = F.softmax(q @ k.transpose(-2,-1) * hs**-0.5, dim=-1)   # 无掩码:每个 token 看全部
        return self.proj((wei @ v).transpose(1,2).contiguous().view(B,T,C))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.ff(self.ln2(x)); return x

# ============ ViT 分类器 ============
class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(patch_dim, dim)                    # ② patch → token
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))                # ③ 可学习 [CLS] token
        self.pos = nn.Embedding(n_patches + 1, dim)                    # ④ 位置编码(+1 给 CLS)
        self.blocks = nn.Sequential(*[Block(dim, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)                          # ⑤ 分类头(只接 CLS)
    def forward(self, img, labels=None):
        B = img.shape[0]
        # ① 切 patch + 拉平:(B,8,8) → (B,16,4)
        x = img.unfold(1, patch, patch).unfold(2, patch, patch).contiguous().view(B, n_patches, patch_dim)
        x = self.patch_proj(x)                                         # (B,16,dim)
        cls = self.cls.expand(B, 1, dim)                               # (B,1,dim)
        x = torch.cat([cls, x], dim=1)                                 # (B,17,dim) CLS 放最前
        x = x + self.pos(torch.arange(n_patches + 1, device=device))   # 加位置编码
        x = self.ln(self.blocks(x))                                    # 多层双向 Transformer
        logits = self.head(x[:, 0])                                    # 只取 CLS 的输出 → 分类
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return logits, loss

# ----------------- 占位PH2 -----------------
# ============ 训练 + 测试 ============
model = ViT().to(device)
print(sum(p.numel() for p in model.parameters())/1e3, 'K parameters')
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 先看一眼形状流转(拿一个 batch 走一遍打印维度)
im, lb = get_batch()
with torch.no_grad():
    B = im.shape[0]
    xp = im.unfold(1,patch,patch).unfold(2,patch,patch).contiguous().view(B,n_patches,patch_dim)
print(f"\n形状流转: 图{tuple(im.shape[1:])} → 切patch {tuple(xp.shape[1:])}(16个patch×4像素)"
      f" → +CLS后 (17,{dim}) → Transformer → 取CLS(1,{dim}) → 分类头 ({n_classes},)\n")

def acc():
    model.eval()
    with torch.no_grad():
        im, lb = get_batch()
        pred = model(im)[0].argmax(-1)
        a = (pred == lb).float().mean().item()
    model.train(); return a

for it in range(max_iters):
    im, lb = get_batch()
    _, loss = model(im, lb)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if it % 200 == 0 or it == max_iters - 1:
        print(f"step {it:>4}: loss {loss.item():.4f}  准确率 {acc()*100:.1f}%")

print("\n==== 测试:判断亮块在哪个象限 ====")
names = ['左上', '右上', '左下', '右下']
model.eval()
for q in range(4):
    img = make_image(q).unsqueeze(0).to(device)
    pred = model(img)[0].argmax(-1).item()
    print(f"真实亮块象限='{names[q]}'  →  ViT 预测='{names[pred]}'  {'✓' if pred==q else '✗'}")

print("""
================================================================
ViT 一句话总结
================================================================
ViT = 把图切成 patch 当 token,加一个 [CLS] 汇总 token + 位置编码,过多层【双向】Transformer,
      最后用 [CLS] 的输出做分类。它和 GPT 几乎一样,区别就两点:
  ① 吃的是图像 patch(不是文字);  ② 注意力【双向】(patch 互相看全图,不像 GPT 有因果掩码)。
本例里模型必须让 CLS 通过注意力"扫描"16 个 patch、发现哪几个 patch 亮 → 定位象限。
真实 ViT(CLIP/SigLIP) 就是这个结构放大版(224图/14patch/几亿参数),在 VLM 里当视觉塔(见 vlm_gpt_vit.py)。""")
