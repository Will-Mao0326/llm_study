"""
learn_agent_harness.py —— 理解 Agent 轨迹是怎么产生的：harness / RLE / verifier / 多轮轨迹

你周报里反复出现、但一直没有体感的几个词，这个脚本用一个玩具 SWE 任务一次讲清：
  - 【任务/环境】一个带 bug 的函数 + 一个测试。修复前测试 fail、修复后 pass。
  - 【RLE(RL Environment)】把任务跑在一个隔离沙箱里，提供"执行代码/跑测试"的能力(这里用假文件系统模拟)。
  - 【harness】驱动模型多轮调工具的"外壳程序"(claude-code / mini-swe-agent 就是它)。
                它负责把"观察"喂给模型、拿到模型要调的工具、执行、再把结果喂回去——循环往复。
  - 【verifier/判分】跑测试看 fail→pass 是否成立，即 F2P(Fail-to-Pass)。这就是 RLVR 的 reward 来源。
  - 【轨迹(trajectory)】这一整串 (观察→思考→动作→结果) 就是一条 agent 轨迹，
                也就是你周报里"抓取轨迹""轨迹数据合成"产出的那个东西。它既能当 SFT 数据，也能当 RL 数据。

关键区别(对照 rl_1.5b.py)：rl_1.5b 是【单轮】prompt→答案；真实 agent 是【多轮】调工具解题。
运行：python learn_agent_harness.py
"""

# ============== 1) 环境(RLE)：假文件系统 + 工具 + verifier ==============
# 真实世界这里是一个 Docker 沙箱(RLE Session)，我们用一个 dict 模拟"仓库文件"。
FS = {
    "calc.py": "def add(a, b):\n    return a - b\n",      # ← bug：加法写成了减法
    "test_calc.py": "from calc import add\nassert add(2, 3) == 5\nassert add(10, 5) == 15\n",
}

def tool_read_file(path):
    """工具①：读文件内容"""
    return FS.get(path, f"<文件 {path} 不存在>")

def tool_edit_file(path, new_content):
    """工具②：覆盖写入文件(模型用它提交修复)"""
    FS[path] = new_content
    return f"已写入 {path}（{len(new_content)} 字符）"

def tool_run_tests():
    """工具③：跑测试(RLE 的 exec/test)。返回 (是否通过, 输出)"""
    import sys, types
    mod = types.ModuleType("calc")              # 把 calc.py 注册成真正的内存模块,
    try:                                        # 这样测试里的 from calc import add 才能导到它
        exec(FS["calc.py"], mod.__dict__)       # 加载被测代码
        sys.modules["calc"] = mod
        exec(FS["test_calc.py"], {})            # 跑断言测试
        return True, "全部测试通过 ✅"
    except AssertionError:
        return False, "测试失败 ❌ (断言不成立)"
    except Exception as e:
        return False, f"运行报错 ❌ ({type(e).__name__}: {e})"
    finally:
        sys.modules.pop("calc", None)           # 清理,避免污染后续运行

# ============== 2) 模型(policy)：这里用脚本模拟，真实场景是 LLM 的输出 ==============
# ⚠️ 真实 agent 里,"下一步调哪个工具"是 LLM 看着历史自己决定的(就是 rl_1.5b 里的采样)。
#    这里为了不依赖真模型、让你看清 harness 机制,用一段写死的"剧本"冒充模型的决策。
#    返回格式:(thought 思考, action 动作dict)。action 的 "tool" 指明调哪个工具。
def mock_policy(history):
    turn = len(history)                          # 第几轮,用来演示"模型随观察推进决策"
    if turn == 0:
        return "我先读一下 calc.py，看看 add 怎么实现的", {"tool": "read_file", "path": "calc.py"}
    if turn == 1:
        return "先跑测试确认问题存在", {"tool": "run_tests"}
    if turn == 2:
        return "测试挂了。add 把加写成了减，我改回 a + b", \
               {"tool": "edit_file", "path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}
    if turn == 3:
        return "改完再跑一次测试验证", {"tool": "run_tests"}
    return "测试通过，任务完成，交卷", {"tool": "finish"}

# ============== 3) harness：驱动"观察→思考→动作→结果"多轮循环的核心 ==============
def run_harness(policy, max_turns=8):
    history = []                                 # 轨迹:每轮存 (thought, action, observation)
    base_pass, _ = tool_run_tests()              # 开跑前先记录初始状态(用于 F2P 判定)
    print(f"[初始] 跑测试基线：{'通过' if base_pass else '失败'}（F2P 要求基线必须是失败）\n")
    for t in range(max_turns):
        thought, action = policy(history)        # ① 模型看历史,决定思考+下一个动作(真实=LLM 生成)
        tool = action["tool"]
        print(f"--- 第 {t+1} 轮 ---")
        print(f"  🤔 思考: {thought}")
        print(f"  🔧 动作: {tool}  {({k:v for k,v in action.items() if k not in ('tool','content')})}")
        if tool == "finish":                     # 模型主动交卷 → 结束循环
            print("  ✋ 模型交卷，退出循环\n"); break
        elif tool == "read_file":
            obs = tool_read_file(action["path"])
        elif tool == "edit_file":
            obs = tool_edit_file(action["path"], action["content"])
        elif tool == "run_tests":
            ok, obs = tool_run_tests()
        else:
            obs = f"<未知工具 {tool}>"
        print(f"  👁 观察(工具返回): {obs.strip()}\n")
        history.append((thought, action, obs))   # ② 把这一轮结果追加进轨迹,进入下一轮
    # ③ verifier：最终判分(F2P = 基线失败 且 结束时通过)
    final_pass, _ = tool_run_tests()
    solved = (not base_pass) and final_pass
    return history, solved

# ============== 4) 跑起来：产出一条完整轨迹 + 判分 ==============
print("=" * 64)
print("用 harness 驱动模型解一道 SWE 任务（修 add 的 bug）")
print("=" * 64)
trajectory, solved = run_harness(mock_policy)

print("=" * 64)
print(f"verifier 判分：F2P {'成立 ✅ reward=1' if solved else '不成立 ❌ reward=0'}（基线失败→修复后通过）")
print(f"这条轨迹共 {len(trajectory)} 轮工具调用，就是一条可入库的 agent 轨迹数据")
print("=" * 64)

print("""
【这条轨迹长什么样 = 周报里'抓取的轨迹数据'】
  一串 (观察 → 思考 → 动作 → 结果) 的多轮序列。它有两种用法：
    - 当 SFT 数据：把整条轨迹当"标准示范",让模型模仿(模仿学习)。周报里 deepseek/glm 蒸馏轨迹就是这个。
    - 当 RL 数据：配上 verifier 的 reward,用 GRPO 训练(试错学习)。周报"反向query RL 实验"就是这个。

【harness 是什么、为什么周报按 harness 分列分数】
  harness = 上面 run_harness 这个循环本身：喂观察→接模型动作→执行工具→喂回结果。
  claude-code / codex / openhands / mini-swe-agent 就是不同的 harness 实现——
  工具集、prompt 模板、停止条件各不同,所以【同一个模型换 harness,分数会差很多】(周报评测表按 harness 分列的原因)。

【RLE 是什么】
  上面的假文件系统 + 三个 tool,真实世界就是 RLE Session：一个隔离 Docker 沙箱,
  提供 read/edit/run_tests 等能力。周报'agent 评估建设'就是把 benchmark 接到 RLE 上远程执行+判分。

【verifier / F2P】
  tool_run_tests + "基线失败→结束通过" 的判定 = F2P verifier,就是 RLVR 的 reward 来源。
  这正是你写 rl_1.5b.py 时那个 verify() 占位,在真实世界的样子。""")

print("=" * 64)
print("一句话总结")
print("=" * 64)
print("""一条 agent 轨迹 = harness 驱动模型反复【观察→思考→调工具→看结果】直到交卷,
最后由 verifier(跑测试 F2P) 判分。harness 是那个循环外壳(claude-code 等),
RLE 是跑工具的沙箱,verifier 产出 reward,轨迹本身就是训练数据(SFT 模仿 / RL 试错)。
对你'数据策略':真正的胜负手是【任务环境构造(PR2Env)+ verifier 质量 + 轨迹多样性】——
这就是周报里 PR-Factory、F2P/P2P、梯度50/50 那些工作在做的事。""")
