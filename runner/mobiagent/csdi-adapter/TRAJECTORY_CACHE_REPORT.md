# 轨迹缓存模块测试报告

## 测试执行摘要

| 测试套件 | 测试数量 | 通过 | 失败 |
|---------|:-------:|:----:|:----:|
| 单元测试 (`test_trajectory_cache.py`) | 44 | 44 | 0 |
| 集成测试 (`test_trajectory_cache_integration.py`) | 18 | 18 | 0 |
| **合计** | **62** | **62** | **0** |

---

## 性能基准结果

测试环境模拟参数：每步 LLM 调用延迟 6080ms（含网络往返），每次设备操作延迟 3ms，每次 LLM 审核调用延迟 6080ms，每任务 5 步 LLM 调用。

### 1. 正常执行 vs 缓存回放（3 项任务）

| 指标 | 数值 |
|------|------|
| 正常执行（LLM 驱动） | 91.554 s |
| 缓存回放 | 0.153 s |
| **加速比** | **598.1×** |
| 节省 LLM 调用次数 | 15 次（3 任务 × 5 步） |
| 缓存命中数 | 3 / 3 |

### 2. 验证器开销对比（3 项精确命中任务）

| 配置 | 耗时 | 额外开销 |
|------|------|---------|
| 无验证器（直接回放） | 0.134 s | — |
| 仅 Stage 1（数值参数替换） | 0.137 s | +3 ms |
| Stage 2 强制 LLM 审核（×3 次调用） | 18.399 s | +18265 ms |

Stage 1 参数替换为纯内存操作，额外开销仅 3ms 可忽略不计。Stage 2 每次 LLM 调用约 6080ms，仅当 Stage 1 置信度不足时触发，正常精确命中不会进入 Stage 2。

### 3. 相似度匹配器延迟对比（2 轮 × 5 候选对，LLM 桩延迟 6080ms/次）

5 个候选对构成：1 个与查询完全相同（identical shortcircuit）、1 个近似匹配（词法 ~0.85，进入 LLM 判断区间）、3 个明显不相关。

| 匹配器 | 总耗时 | API 调用次数 | 说明 |
|--------|--------|:-----------:|------|
| LexicalMatcher | 0.000 s | 0 | 纯字符计算，无 API |
| LLMMatcher（每轮清空缓存） | 48.702 s | 8 | 完全相同对由 `text1==text2` 短路（不调用 LLM），其余 4 对 × 2 轮 = 8 次 |
| HybridMatcher（短路 + 缓存） | 6.094 s | 1 | 词法 ≥ 0.95 直接命中；< 0.35 直接跳过；仅第 1 轮对模糊对调用一次 LLM，第 2 轮缓存命中 |

HybridMatcher 比 LLMMatcher 快约 **8×**，LLM 调用从 8 次降至 1 次；随着查询轮次增加，HybridMatcher 的 LLM 调用次数固定为 1（缓存持续命中），而 LLMMatcher 则线性增长（每轮 4 次）。

### 4. 多任务序列基准（备忘录 × 2 + WLAN + 设置 + 计算器）

| 阶段 | 耗时 | 说明 |
|------|------|------|
| 首轮（LLM 执行，5 项任务） | 152.611 s | 结果写入缓存 |
| 次轮（缓存回放，10 次运行） | 0.463 s | 同 5 项任务各重复一次 |
| **加速比** | **329.6×** | 命中 10 / 10，失误 0 / 10 |

---

## 模块设计

### 整体架构

```
TrajectoryCache
├── SimilarityMatcher（相似度匹配，决定是否命中缓存）
│   ├── LexicalMatcher        纯词法，无 API 调用
│   ├── LLMMatcher            语义匹配，每次比较调用一次 LLM
│   └── HybridMatcher         词法短路 + LLM 兜底（推荐）
│
└── TrajectoryReviewer（命中后验证，防止参数不同的任务错误回放）
    ├── ParameterSubstitutor  Stage 1：数值参数替换，零 API 调用
    └── LLMTrajectoryReviewer Stage 2：LLM 审核，仅在 Stage 1 置信度不足时触发
```

执行流程（每次任务）：

```
新任务到来
  │
  ├─ TrajectoryCache.find_and_prepare()
  │     ├─ 相似度匹配（find_best_match）
  │     │     ├─ 未命中 → 进入正常 LLM 执行
  │     │     └─ 命中（score >= threshold）→
  │     └─ TrajectoryReviewer.review()
  │           ├─ Stage 1: ParameterSubstitutor
  │           │     ├─ 检测到数值变化且值存在于动作 text 字段 → 直接替换，confidence=1.0
  │           │     ├─ 任务几乎完全相同（词法得分 ≥ 0.98） → confidence=1.0，无需修改
  │           │     └─ 其他情况（名称变化、非数值差异等）→ confidence=0.0，进入 Stage 2
  │           └─ Stage 2: LLMTrajectoryReviewer（仅在 confidence < 0.8 时触发）
  │                 ├─ "ok"     → 原样回放
  │                 ├─ "patch"  → 用 LLM 返回的修改后序列回放
  │                 └─ "reject" → 回退至正常 LLM 执行
  │
  └─ replay_trajectory() 或 task_in_app()
```

---

### 核心类说明

#### `TrajectoryCache`

JSON 持久化的轨迹存储，按（app_package, 任务描述）检索。

| 方法 | 说明 |
|------|------|
| `save_trajectory(...)` | 保存成功轨迹（末尾必须为 `done/success`，否则拒绝） |
| `find_best_match(task, pkg)` | 返回 `(trajectory, score)`，不触发验证器 |
| `find_and_prepare(task, pkg)` | 返回 `(trajectory_or_None, score, decision)`，含验证器处理 |

缓存条目包含 `screen_size` 字段；回放时若当前设备分辨率不同，坐标自动等比缩放。

---

#### 相似度匹配器

**`LexicalMatcher`**

```python
score = max(SequenceMatcher.ratio(), token_jaccard)
```

- `SequenceMatcher.ratio()`：字符级最长公共子序列得分
- `token_jaccard`：CJK + ASCII 词元的 Jaccard 系数
- 无外部依赖，完全离线，适合对语义准确性要求不高的场景

**`LLMMatcher`**

调用 OpenAI 兼容接口，要求模型返回 `{"score": 0.0~1.0}`：

```
判断以下两个手机操作任务是否描述了相同的操作目标，
返回一个 0 到 1 之间的相似度分数（JSON 格式）。
任务A：{task1}
任务B：{task2}
```

内置两项优化：词法预过滤（词法得分 < 0.3 直接跳过 LLM）；进程内结果缓存（同一对任务不重复调用）。

**`HybridMatcher`**（推荐）

| 词法得分区间 | 决策 | LLM 调用 |
|------------|------|:--------:|
| ≥ 0.95 | 直接命中 | 否 |
| < 0.35 | 直接未命中 | 否 |
| 0.35 ~ 0.95 | 调用 LLM | 是 |

---

#### 轨迹验证器

**`ParameterSubstitutor`（Stage 1）**

检测任务描述中变化的数值 token（正则 `(?<![a-zA-Z_])\d+(?:\.\d+)?%?(?![a-zA-Z0-9_])`，避免 `\b` 在 CJK 字符旁失效的问题），并在动作序列的 `text` 字段中替换。

升级至 Stage 2 的条件：
- 检测到数值变化，但旧值未出现在任何动作的 `text` 字段（说明该值是从 UI 列表中选择的，而非手动输入）
- 未检测到数值变化，但任务描述词法相似度 < 0.98（存在名称、选项等非数值差异）

**`LLMTrajectoryReviewer`（Stage 2）**

提示词结构：

```
【已缓存任务】：{cached_task}
【新任务】：{new_task}
【缓存的动作序列】：{compact_actions_json}

请判断能否将上述动作序列用于完成新任务：
1. 可直接复用：{"decision": "ok"}
2. 需小幅修改，返回修改后的完整序列：{"decision": "patch", "actions": [...]}
3. 无法复用：{"decision": "reject"}
```

API 调用失败时，保守地返回 `reject`，确保不会因网络问题导致错误回放。

---

### 缓存文件格式

```json
{
  "version": 1,
  "trajectories": [
    {
      "id": "uuid",
      "task_description": "用计算器计算100加200",
      "app_package": "com.ohos.calculator",
      "app_name": "计算器",
      "device_type": "OpenHarmony",
      "timestamp": "2026-06-08T10:00:00",
      "screen_size": [1080, 2340],
      "actions": [
        {"type": "input",  "text": "100", "action_index": 1},
        {"type": "click",  "position_x": 810, "position_y": 900, "action_index": 2},
        {"type": "input",  "text": "200", "action_index": 3},
        {"type": "click",  "position_x": 810, "position_y": 1200, "action_index": 4},
        {"type": "done",   "status": "success", "action_index": 5}
      ]
    }
  ]
}
```

---

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_trajectory_cache on\|off` | `on` | 开启/关闭缓存与回放 |
| `--trajectory_cache_matcher lexical\|llm\|hybrid` | `lexical` | 相似度匹配策略 |
| `--trajectory_cache_threshold <float>` | `0.9` | 触发回放的最低相似度得分 |
| `--trajectory_cache_review on\|off` | `on` | 开启参数替换 + LLM 审核验证器 |
| `--trajectory_cache_dir <path>` | `<data_dir>/trajectory_cache` | 缓存文件目录 |

---

### 相关文件

| 文件 | 说明 |
|------|------|
| `csdi-adapter/trajectory_cache.py` | 全部缓存类：`TrajectoryCache`、三种匹配器、`TrajectoryReviewer`、`ParameterSubstitutor`、`LLMTrajectoryReviewer` |
| `mobiagent.py` — `replay_trajectory()` | 在设备上执行缓存动作序列，含坐标缩放 |
| `mobiagent.py` — `execute_single_task()` | 任务前检索缓存（`find_and_prepare`），完成后保存轨迹 |
| `csdi-adapter/tests/test_trajectory_cache.py` | 44 个单元测试（匹配器、替换器、审核器、缓存存取） |
| `csdi-adapter/tests/test_trajectory_cache_integration.py` | 18 个集成测试 + 4 项性能基准 |
| `csdi-adapter/TRAJECTORY_CACHE.md` | 详细中文使用文档 |
