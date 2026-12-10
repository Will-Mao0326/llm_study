"""
learn_vlm_cua.py —— 理解多模 agent：图像怎么进 LLM(VLM) + GUI/CUA agent 怎么点屏幕(grounding)

你周报里的 Visual Coding、多模搜索、osworld(CUA)、GUI/phone agent，背后就两个新东西：
  1. 【VLM】图像怎么变成 token 喂进 LLM —— 和文本 token 一样走同一个 Transformer。
       做法:图像切成 patch → 每个 patch 拉平 → 线性投影到 d_model → 得到"图像 token",拼在文本 token 前面。
  2. 【grounding + CUA】agent 看屏幕截图、输出"点哪个坐标" —— 动作空间从"下一个 token"变成"click(x,y)/type"。
       CUA(Computer-Use Agent) 的循环:看截图 → 想 → 点/输入 → 看新截图,和 learn_agent_harness 一个套路,只是观察是图。

对照 rl_1.5b.py:那是纯文本、动作=生成token;这里观察里多了图像、动作里多了鼠标坐标。
运行:python learn_vlm_cua.py
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)

print("=" * 64)
print("例1：一张图怎么变成 LLM 能吃的 token(VLM 的核心)")
print("=" * 64)
# 造一张 4x4 的"灰度图"(真实是 224x224x3,这里缩到最小好观察)
img = torch.arange(16, dtype=torch.float32).reshape(4, 4)
print("原始图像 (4x4 像素):\n", img.numpy().astype(int))

patch = 2                                           # patch 大小 2x2(真实常用 14x14 或 16x16)
d_model = 6                                         # LLM 的词向量维度(真实几千,这里 6)
patches = []
for i in range(0, 4, patch):
    for j in range(0, 4, patch):
        p = img[i:i+patch, j:j+patch].reshape(-1)   # 取一个 2x2 小块,拉平成长度 4 的向量
        patches.append(p)
patches = torch.stack(patches)                      # (4, 4): 4 个 patch,每个 4 维
print(f"\n切成 {patches.size(0)} 个 patch,每个拉平成 {patches.size(1)} 维:\n", patches.numpy().astype(int))

proj = torch.nn.Linear(patch*patch, d_model, bias=False)   # 视觉投影层:patch 维 → d_model
img_tokens = proj(patches)                          # (4, 6): 4 个"图像 token",每个 6 维
print(f"\n经过线性投影 Linear({patch*patch}->{d_model}),得到 {img_tokens.size(0)} 个图像 token,每个 {img_tokens.size(1)} 维")
print("图像 token (前2个):\n", img_tokens[:2].detach().numpy().round(2))
print("""→ 关键:一张图 = N 个 token(这里 4 个)。它们和文本 token 拼在一起 [图token...][文本token...],
   送进【同一个】Transformer。所以 VLM = 普通 LLM + 一个把图切块投影成 token 的"视觉前端"。
   真实里视觉前端是个 ViT 编码器(不是单层 Linear),但"图→一串 token→并进文本序列"这个本质不变。
   注意:图像 token 很占长度!一张高清图可能几百~上千 token → 直接吃掉上下文,这就是周报要 zoom_in 抠细节的原因。""")

print("\n" + "=" * 64)
print("例2：grounding —— agent 看屏幕,输出'点哪个坐标'")
print("=" * 64)
# 一个 8x8 的"屏幕",0=空白,1=登录按钮所在格
H = W = 8
screen = torch.zeros(H, W)
btn_r, btn_c = 2, 5                                 # 登录按钮在 (行2, 列5)
screen[btn_r, btn_c] = 1
print("屏幕 (8x8, 1=登录按钮):")
print(screen.numpy().astype(int))
print(f"""
grounding = 模型把"登录按钮"这个语义,对应到屏幕上的精确坐标 (x={btn_c}, y={btn_r})。
这是 GUI agent 最核心也最难的能力:文本 LLM 只需选 token,GUI agent 还要【预测连续坐标】。
周报里"exp2 训练后 grounding 能力出问题、专门修"就是指这个——坐标点不准,再聪明也白搭。""")

print("\n" + "=" * 64)
print("例3：CUA agent 循环 —— 看截图→思考→点击→看新截图(和 learn_agent_harness 同构)")
print("=" * 64)
state = {"clicked": None, "done": False}            # 环境状态

def render():                                       # "截图":把当前屏幕给 agent 看
    s = screen.clone()
    return s

def tool_click(x, y):                               # 动作:点击坐标 (x=列, y=行)
    state["clicked"] = (y, x)
    if (y, x) == (btn_r, btn_c):
        state["done"] = True
        return f"点击 ({x},{y}) → 命中登录按钮,页面跳转 ✅"
    return f"点击 ({x},{y}) → 空白处,无反应"

def mock_cua_policy(obs, turn):                     # 假模型:真实是 VLM 看截图输出动作
    if turn == 0:
        return "截图里按钮在偏右上,我先试着点一下中间", {"tool": "click", "x": 4, "y": 4}
    # 第二轮:gnd 到按钮真实位置(模拟模型从反馈中修正)
    ones = (obs == 1).nonzero()[0]
    return "刚才点空了。重新定位按钮坐标再点", {"tool": "click", "x": int(ones[1]), "y": int(ones[0])}

for turn in range(4):
    obs = render()
    thought, act = mock_cua_policy(obs, turn)
    print(f"--- 第 {turn+1} 轮 ---")
    print(f"  👁 观察: 一张 8x8 截图(含按钮)")
    print(f"  🤔 思考: {thought}")
    print(f"  🖱 动作: click(x={act['x']}, y={act['y']})")
    res = tool_click(act["x"], act["y"])
    print(f"  📄 结果: {res}\n")
    if state["done"]:
        break
print(f"verifier 判分: {'成功点中按钮 ✅ reward=1' if state['done'] else '未命中 ❌ reward=0'}")

print("\n" + "=" * 64)
print("一句话总结")
print("=" * 64)
print("""多模 agent = 在你已懂的文本 agent 上加两件事:
  ① VLM:图像切 patch→投影成 token→拼进文本序列,走同一个 Transformer(例1);
  ② grounding+CUA:观察变成截图、动作变成 click(x,y)/type,循环还是 观察→想→动作→新观察(例2/3)。
难点:图像 token 吃上下文(要 zoom_in 省着用)、坐标 grounding 不准(周报专门修)。
对你'数据策略':胜负手是【截图-动作轨迹的采集/合成 + 坐标标注质量 + 任务多样性】——
就是周报 osworld/Prospector/GUI-Grounding 数据在做的事。""")
