"""
learn_long_context.py —— 理解长上下文(256k)：为什么贵、怎么外推位置、长文数据怎么合成

你周报里"训练/推理 max-seqlen 256k""长文评估""长文数据合成"背后的三个核心问题：
  1. 【为什么贵】注意力是 O(n²),KV cache 随长度线性涨 → 长度翻倍,算力/显存暴涨。
  2. 【位置外推】模型只在 4k/32k 上训过,怎么让它在 128k/256k 上还работ? → RoPE 的 PI/NTK/YaRN(接你的 learn_rope.py)。
  3. 【数据合成】为什么把长文档直接拼起来训【学不到】长程依赖? 怎么造"必须跨很远才能答"的数据(NIAH / LongFaith / CoC)。

运行:python learn_long_context.py
"""

import math

print("=" * 64)
print("例1：为什么长上下文那么贵(注意力 O(n²) + KV cache 线性增长)")
print("=" * 64)
print(f"{'序列长度':>10} | {'注意力矩阵格子数':>18} | {'相对1k倍数':>10} | {'KV cache(估)':>14}")
n_layer, d_model, bytes_per = 28, 2048, 2           # 假设一个 1.5B 级模型,bf16
for L in [1024, 8192, 32768, 131072, 262144]:
    attn_cells = L * L                              # 每个 head 的注意力分数矩阵 = L×L
    rel = attn_cells / (1024 * 1024)                # 相对 1k 的倍数
    kv_bytes = 2 * L * n_layer * d_model * bytes_per # KV cache: 2(K和V)×长度×层×维×字节
    print(f"{L:>10} | {attn_cells:>18,} | {rel:>9.0f}x | {kv_bytes/1e9:>11.2f} GB")
print("""→ 注意力矩阵是 L²:长度从 1k 到 256k(256倍),注意力计算量涨 256²≈6.5万倍!
   KV cache 随长度线性涨:256k 时光 KV 就要几十 GB(还只是一个样本)。
   这就是为什么长文训练那么烧卡、要上下文并行(CP)/稀疏注意力/MLA(你学过的压 KV)来救。""")

print("\n" + "=" * 64)
print("例2：位置外推 —— 只在 4k 训过,怎么跑 16k(RoPE 的 Position Interpolation)")
print("=" * 64)
trained_len = 4096
target_len = 16384
scale = target_len / trained_len
print(f"模型训练时只见过位置 0~{trained_len-1};现在要处理 {target_len} 长度。")
print(f"直接外推(位置 4096~16383 从没见过)→ 模型懵,困惑度爆炸。\n")
print(f"PI(位置插值)做法:把所有位置【除以 scale={scale:.0f}】,压回训练见过的范围:")
for p in [0, 4000, 8000, 16000]:
    print(f"  真实位置 {p:>6}  →  PI 后 {p/scale:>7.1f}  (落在 0~{trained_len} 内,模型认得)")
print(f"""
→ PI:牺牲一点相邻 token 的分辨率(都挤密了),换"不超出训练范围"。
   NTK/YaRN 是更聪明的变体:不均匀缩放(高频少压、低频多压),长度外推质量更好,2026 主流用 YaRN。
   这正是你 learn_rope.py 里 RoPE 的延伸——RoPE 决定"位置怎么编码",PI/NTK/YaRN 决定"怎么把它拉长"。""")

print("\n" + "=" * 64)
print("例3：长文数据合成 —— 为什么拼长文档没用,怎么造'必须跨很远才能答'的数据")
print("=" * 64)
# 造一个"干草堆":一堆无关填充句 + 一根"针"(关键事实)藏在中间 + 结尾提问
filler = "今天天气不错，适合散步。"
needle = "【关键信息】仓库的门禁密码是 7391。"
question = "请问仓库的门禁密码是多少？"

depth = 12                                           # 针藏在第几句(模拟藏在长文中段)
total = 25
haystack = [filler] * total
haystack[depth] = needle                             # 把针插进去
context = "".join(haystack) + question
print(f"构造一段长文:{total} 句填充,第 {depth} 句藏了'针'(门禁密码),结尾提问。")
print(f"针的位置:字符第 {len(''.join(haystack[:depth]))} 个 ~ ,离结尾问题约 {len(''.join(haystack[depth+1:]))} 字符远。")
print(f"\n要答对,模型必须【回看很远】找到那根针 —— 这就是 NIAH(Needle-In-A-Haystack)评测法。\n")
print("""【为什么直接拼长文档训练【学不到】长程依赖】
  预训练 loss 是"预测下一个词"。长文里绝大多数词,看前面几十个词就能预测对(局部足够),
  loss 几乎全被"局部预测"主导 → 模型根本没动力去用 128k 外的信息 → 长程能力练不出来。

【所以长文数据要【刻意构造长程依赖】(LongFaith / CoC 这类方法的核心思路)】
  - NIAH 式:把答案所需的"针"故意插到很远处,问题放结尾 → 逼模型跨长程检索。
  - 多文档聚合:答一个问题要综合散落在多篇文档里的线索(周报多模搜索的多跳也是这思路)。
  - 长链推理(CoC/Chain-of-...):把推理链拉长,中间结论要引用很前面的内容。
  - LongFaith 类:保证长文里的 QA"忠实"于原文、答案确实依赖长距离证据,而不是模型瞎编。
  一句话:长文数据的价值不在"长",而在"答案是否真的依赖远处的信息"。""")

print("\n" + "=" * 64)
print("一句话总结")
print("=" * 64)
print("""长上下文三件事:
  ① 贵:注意力 O(n²)+KV cache 线性涨 → 靠 CP/稀疏注意力/MLA 压(例1);
  ② 外推:RoPE 的 PI/NTK/YaRN 把"训练没见过的位置"拉回可用范围(例2,接 learn_rope.py);
  ③ 数据:朴素拼长文学不到长程依赖(loss 被局部主导),要刻意造"答案依赖远处信息"的数据
     (NIAH/多文档聚合/长链推理/LongFaith),并用 NIAH 评测(例3)。
对你'数据策略':长文的胜负手是【构造真·长程依赖的合成数据 + 保证答案忠实于长上下文】,
这正是周报"长文数据合成"在做的,也是你最该发力的点。""")
