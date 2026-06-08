# 轨迹缓存（Trajectory Cache）

轨迹缓存通过记录成功的动作序列，在遇到相同或相似任务时直接回放，跳过全部 LLM 调用，从而加速 OpenHarmony 上的重复性任务执行。

## 背景与动机

MobiAgent 正常运行时，每一步至少需要一次 LLM API 调用（decider，可选 grounder）。对于重复性任务——例如多次运行同一基准测试套件，或导航路径相同的任务——这部分延迟会不断累积。轨迹缓存将其消除：一个原本需要 6 × `API_TIMEOUT` 的 6 步任务，命中缓存后可在数秒内完成。

## 工作原理

### 记录阶段（首次运行）

```
execute_single_task()
  └─ task_in_app()        ← 正常的 LLM 驱动循环
       └─ actions.json    ← 任务结束后写入
  └─ TrajectoryCache.save_trajectory()
       └─ cache.json      ← 仅在成功时追加
```

只有以 `{"type": "done", "status": "success"}` 结尾的轨迹才会被保存；失败或超时的运行将被丢弃。

### 回放阶段（后续运行）

```
execute_single_task()
  └─ TrajectoryCache.find_and_prepare()   ← 相似度检索 + 参数验证
       ├─ 未命中 → task_in_app()          ← 正常流程，完成后保存
       └─ 命中 → TrajectoryReviewer.review()
              ├─ Stage 1: ParameterSubstitutor（数值替换，无 API 调用）
              │     ├─ 高置信度 → replay_trajectory()  ← 仅调用设备接口
              │     └─ 低置信度 → 进入 Stage 2
              └─ Stage 2: LLMTrajectoryReviewer（一次 LLM 调用）
                    ├─ ok     → replay_trajectory()
                    ├─ patch  → replay_trajectory()（使用 LLM 修改后的序列）
                    └─ reject → task_in_app()（回退到正常执行）
```

## 相似度匹配方式

系统提供三种匹配策略，可通过 `--trajectory_cache_matcher` 参数选择。

### 1. LexicalMatcher（词法匹配，默认）

使用标准库实现，无需任何 API 调用。对两段任务描述分别计算：

| 指标 | 方法 |
|------|------|
| 字符级相似度 | `difflib.SequenceMatcher.ratio()` |
| 词元级相似度 | CJK + ASCII 词元的 Jaccard 系数 |

最终得分取两者中的较大值：`score = max(seq_ratio, jaccard)`。

**优点：** 速度快、无外部依赖、完全离线。  
**缺点：** 无法识别同义改写（如"调高亮度"与"把屏幕调亮"词元不重叠，得分偏低）。

### 2. LLMMatcher（大模型匹配）

调用 OpenAI 兼容接口（默认复用 `planner_client`），将两段任务描述发送给模型，要求其返回语义相似度分数：

```
判断以下两个手机操作任务是否描述了相同的操作目标，
返回一个 0 到 1 之间的相似度分数（JSON 格式）。

任务A：{task1}
任务B：{task2}

请仅返回 JSON，例如：{"score": 0.9}
```

为节省 API 用量，内置两项优化：

- **词法预过滤**：词法得分低于 `pre_filter_threshold`（默认 0.3）时直接判定为不匹配，跳过 LLM 调用。
- **结果缓存**：同一对任务描述的查询结果在进程内缓存，不重复调用 API。

**优点：** 能理解同义词、改写和领域语义，准确率高。  
**缺点：** 每次匹配需要一次 LLM 调用，有网络延迟；LLM 服务不可用时自动降级为词法得分。

### 3. HybridMatcher（混合匹配，推荐）

以词法得分作为快速预判，仅在结果模糊的中间区间调用 LLM，兼顾速度与语义准确性。

| 词法得分范围 | 决策 |
|------------|------|
| ≥ `lexical_shortcircuit`（默认 0.95） | 直接命中，不调用 LLM |
| < `llm_candidate_floor`（默认 0.35） | 直接未命中，不调用 LLM |
| 介于两者之间 | 调用 LLM 判断 |

**优点：** 对明显相同或明显不同的任务零 LLM 开销；仅对语义模糊的边界情况使用 LLM。  
**缺点：** 仍依赖 LLM 服务（尽管调用频率远低于纯 LLM 模式）。

### 各方式对比

| | LexicalMatcher | LLMMatcher | HybridMatcher |
|-|:-:|:-:|:-:|
| 速度 | ★★★ | ★ | ★★ |
| 语义准确性 | ★ | ★★★ | ★★★ |
| 离线可用 | ✓ | ✗ | 部分 |
| API 用量 | 0 | 每次查询 1 次 | 仅模糊情况 |

### 典型得分示例

| 任务 A | 任务 B | Lexical | LLM（参考） |
|--------|--------|:-------:|:-----------:|
| `打开设置应用` | `打开设置应用` | 1.00 | 1.00 |
| `打开设置，将亮度调到最高` | `打开设置，调整亮度到最高` | 0.83 | ~0.95 |
| `调高屏幕亮度` | `把屏幕调亮` | 0.25 | ~0.90 |
| `打开相机拍照` | `在备忘录中创建新笔记` | 0.00 | ~0.05 |

第三行体现了词法匹配的局限：字面差异大但语义完全相同的任务，只有 LLM 能正确判断。

## 参数匹配问题与轨迹验证

### 问题背景

当两个任务语义高度相似但参数不同时（例如"在备忘录写100"与"在备忘录写200"），直接回放缓存轨迹会导致错误行为。轨迹验证器（`TrajectoryReviewer`）在回放前自动检测并处理此类问题。

### 两阶段验证流程（Option C — 混合策略）

**Stage 1：数值参数替换（`ParameterSubstitutor`）**

系统自动比对新旧任务描述中的数值 token，若发现差异则尝试在动作序列的 `text` 字段中进行替换：

| 情况 | 处理方式 |
|------|---------|
| 发现数值变化（如 100→200）且该值出现在 `input`/`click_input` 动作中 | 直接替换，置信度=1.0，无 API 调用 |
| 发现数值变化但该值不在动作文本字段中（如从列表选择的值） | 置信度=0.0，升级至 Stage 2 |
| 无数值差异且任务描述极度相似（≥0.98） | 直接回放，置信度=1.0 |
| 无数值差异但任务描述存在其他差异（如名称变化） | 置信度=0.0，升级至 Stage 2 |

**Stage 2：LLM 轨迹审核（`LLMTrajectoryReviewer`）**

仅在 Stage 1 置信度不足时调用，每次缓存命中最多一次 LLM 调用：

```
判断新旧任务差异，返回以下三种决策之一：
• "ok"     → 轨迹可直接复用
• "patch"  → 轨迹需小幅修改（LLM 返回修改后的完整序列）
• "reject" → 轨迹无法复用，回退至正常 LLM 执行
```

### 典型场景示例

| 场景 | 缓存任务 | 新任务 | 处理结果 |
|------|---------|--------|---------|
| 数值参数变化 | 在备忘录写100 | 在备忘录写200 | Stage 1 替换 text 字段，直接回放 |
| 人名替换 | 发邮件给张三 | 发邮件给李四 | Stage 1 无法处理，升级至 LLM |
| 从 UI 列表选值 | 选择优先级：高 | 选择优先级：低 | Stage 1 无法找到值，升级至 LLM |
| 完全不同流程 | 打开相机拍照 | 发送短信 | LLM 返回 reject，正常执行 |

### 关闭验证器

如需禁用验证直接回放（原有行为），可设置：

```bash
python -m runner.mobiagent.mobiagent \
  --trajectory_cache_review off \
  ...
```

## 坐标缩放

缓存条目会记录录制时的屏幕分辨率。回放时，若设备分辨率与缓存不符，所有绝对像素坐标将等比例缩放：

```
x_replay = x_cached × (当前宽度 / 缓存宽度)
y_replay = y_cached × (当前高度 / 缓存高度)
```

## 缓存文件格式

所有条目存储在单个 JSON 文件中（默认路径：`<data_dir>/trajectory_cache/cache.json`）：

```json
{
  "version": 1,
  "trajectories": [
    {
      "id": "a1b2c3d4-...",
      "task_description": "打开设置应用，将屏幕亮度调到最高",
      "app_package": "com.ohos.settings",
      "app_name": "设置",
      "device_type": "OpenHarmony",
      "timestamp": "2026-06-07T10:00:00",
      "screen_size": [1080, 2340],
      "actions": [
        {"type": "click", "position_x": 540, "position_y": 400, "action_index": 1},
        {"type": "swipe", "press_position_x": 540, "press_position_y": 1638,
         "release_position_x": 540, "release_position_y": 702, "direction": "up",
         "action_index": 2},
        {"type": "done", "status": "success", "action_index": 3}
      ]
    }
  ]
}
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_trajectory_cache on\|off` | `on` | 开启/关闭缓存与回放 |
| `--trajectory_cache_matcher lexical\|llm\|hybrid` | `lexical` | 相似度匹配策略 |
| `--trajectory_cache_dir <路径>` | `<data_dir>/trajectory_cache` | 缓存文件所在目录 |
| `--trajectory_cache_threshold <浮点数>` | `0.9` | 触发回放所需的最低相似度分数 |
| `--trajectory_cache_review on\|off` | `on` | 开启参数替换+LLM验证，防止参数不同的任务错误回放 |

使用示例：

```bash
# 默认：词法匹配（离线，无 API 调用）
python -m runner.mobiagent.mobiagent --device OpenHarmony

# 大模型匹配（语义准确，需要 LLM 服务）
python -m runner.mobiagent.mobiagent --device OpenHarmony \
  --trajectory_cache_matcher llm

# 混合匹配（推荐：兼顾速度与语义）
python -m runner.mobiagent.mobiagent --device OpenHarmony \
  --trajectory_cache_matcher hybrid

# 关闭缓存
python -m runner.mobiagent.mobiagent --device OpenHarmony \
  --use_trajectory_cache off

# 降低阈值以允许更宽松的匹配
python -m runner.mobiagent.mobiagent --device OpenHarmony \
  --trajectory_cache_matcher hybrid \
  --trajectory_cache_threshold 0.75
```

## 运行测试

缓存模块不依赖设备连接，LLM 测试使用桩对象，可在完全离线环境下运行：

```bash
python runner/mobiagent/csdi-adapter/tests/test_trajectory_cache.py
```

预期输出：`44 passed, 0 failed`。

## 相关文件

| 文件 | 作用 |
|------|------|
| `csdi-adapter/trajectory_cache.py` | `TrajectoryCache`、`LexicalMatcher`、`LLMMatcher`、`HybridMatcher`、`TrajectoryReviewer`、`LLMTrajectoryReviewer`、`ParameterSubstitutor` |
| `mobiagent.py` — `replay_trajectory()` | 在设备上执行缓存的动作序列 |
| `mobiagent.py` — `execute_single_task()` | 每次任务前检索缓存（含参数验证）、完成后保存轨迹 |
| `csdi-adapter/tests/test_trajectory_cache.py` | 44 个单元测试 |
