# ResearchHarness 统一生产与评测系统实施规划

## 1. 最终目标

建设一个以 ResearchHarness 核心 ReAct runtime 为唯一执行引擎的仓库，同时支持：

- 训练数据批量生产；
- BrowseComp、DeepSearchQA、WideSearch 等 benchmark 评测；
- OpenAI-compatible 原生 structured tool calling；
- 完整保留每次调用的 `reasoning_content`、`tool_calls` 和 `tool_call_id`；
- 忠实记录模型每次实际收到的 `messages + tools`；
- 上下文压缩、回滚或改写后的真实请求可追溯；
- 可校验、可恢复、可直接用于 SFT 的 JSONL 导出。

核心原则：生产和评测只能在输入 loader 与结束后的 consumer/judge 上不同；runtime、prompt、tools、context policy、模型参数和预算必须共用同一配置与同一代码路径。

## 2. 总体架构

```text
                      ┌─ Training Query Loader
                      │
                      ├─ BrowseComp Loader
                      │
                      ├─ DeepSearchQA Loader
                      │
                      └─ WideSearch Loader
                                 │
                                 ▼
                   run_episode(EpisodeInput, RuntimeConfig)
                                 │
              ┌──────────────────┴──────────────────┐
              │   ResearchHarness Core Runtime      │
              │ native FC / context / tools / retry │
              └──────────────────┬──────────────────┘
                                 │
                        Canonical Event Log
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
          SFT Validator/Exporter           Benchmark Consumer
          step / episode / reject          dataset judge/report
```

## 3. 推荐仓库结构

```text
src/unified_harness/
  runtime/
    react_runtime.py          # 基于 ResearchHarness 核心，唯一 ReAct loop
    model_adapter.py          # OpenAI/vLLM/SGLang provider 归一化
    tool_registry.py          # 工具 schema、执行与结果归一化
    context_manager.py        # compaction 与 context revision
    recorder.py               # 模型边界事件记录
    config.py                 # 唯一 RuntimeConfig

  schemas/
    episode.py
    events.py
    sft.py

  production/
    query_loader.py
    batch_runner.py
    manifest.py

  exporters/
    validator.py
    sft_step.py
    sft_episode.py
    rejected.py

  benchmarks/
    base.py
    browsecomp.py
    deepsearchqa.py
    widesearch.py
    judges.py

  tools/
    search.py
    visit.py
    python.py

tests/
  fake_provider/
  golden/
  runtime/
  exporters/
  benchmarks/

configs/
  runtime.yaml
  production.yaml
  benchmarks/

scripts/
  produce.py
  evaluate.py
  export_sft.py
  validate_runs.py
```

## 4. 核心接口

系统只能有一个 episode 执行入口：

```python
result = run_episode(
    episode=EpisodeInput(id=sample_id, query=query, metadata=metadata),
    config=runtime_config,
    tools=tool_registry,
    recorder=event_recorder,
)
```

生产入口负责批量提交 `EpisodeInput`，评测入口负责读取数据集并将 `EpisodeResult` 交给 judge。二者不得实现或继承另一套 agent loop。

`RuntimeConfig` 至少固定：

- model、endpoint、sampling 参数；
- system prompt 版本；
- tool registry 版本；
- max turns、token/tool/time budget；
- context compaction 策略；
- retry policy；
- native-FC-only 开关；
- runtime 代码版本与配置 hash。

每条结果保存 `runtime_config_hash`，用来证明训练生产与 benchmark 运行条件一致。

## 5. Canonical Event Log

不要把最终 `messages` 当作唯一真相。每次模型调用都记录不可变事件：

```json
{
  "event_type": "llm_call",
  "episode_id": "...",
  "sequence": 7,
  "context_revision": 1,
  "request": {
    "model": "...",
    "messages": [],
    "tools": [],
    "tool_choice": "auto",
    "sampling": {}
  },
  "raw_response": {},
  "response": {
    "role": "assistant",
    "content": null,
    "reasoning_content": "...",
    "tool_calls": []
  },
  "usage": {},
  "finish_reason": "tool_calls",
  "accepted": true
}
```

另行记录：

- `tool_started` / `tool_finished`；
- `context_revision`；
- `retry`；
- `budget_exhausted`；
- `episode_finished` / `episode_failed`。

compaction 事件必须保存 `pre_messages`、summary request/response、`post_messages` 和 revision 编号。

## 6. SFT 导出规则

提供两种明确不同的输出：

### `sft_step.jsonl`

每个 accepted LLM call 一个训练样本：

- 输入为该次实际发送的 `messages + tools`；
- label 为该次真实 assistant response；
- 最适合发生 context compaction 的长轨迹；
- 默认推荐格式。

### `sft_episode.jsonl`

只有满足下列条件才导出整条 episode：

- 没有 compaction、rollback 或 history rewrite；
- tool call ID 全部唯一且完整配对；
- 没有文本/XML fallback；
- 所有消息均来自真实模型请求和工具结果；
- episode 正常终止。

发生 context revision 时必须切为 segment，不能把模型已经看不到的旧历史重新拼成一条虚假的完整轨迹。

不合格样本进入 `rejected.jsonl`，同时保存明确 reason codes。

## 7. 分阶段实施

### Phase 0：规格冻结与上游锁定（0.5–1 天）

交付：

- 固定 ResearchHarness 上游 commit；
- 保存 MIT license 与来源说明；
- 冻结 event schema、SFT schema 和 RuntimeConfig；
- 制作三条 golden trajectories：单工具、多工具、context compaction。

验收：schema 可表达所有真实请求/响应，不需要从文本反向猜测工具调用。

### Phase 1：提取唯一 runtime（1–2 天）

交付：

- 将 ResearchHarness 核心封装为独立 runtime package；
- 暴露唯一 `run_episode()`；
- provider adapter 统一 `reasoning_content` / `reasoning` 差异；
- production 模式强制 `native_fc_only=True`。

验收：发现 `<tool_call>` XML 或无法获得结构化 tool calls 时明确拒绝样本，而不是静默转换。

### Phase 2：精确记录与上下文语义（1–2 天）

交付：

- 在实际 API 调用边界记录最终 request；
- 保存 raw response 和 canonical response；
- 工具结果只 post-process 一次，同一结果写入 history 与 event log；
- 所有 context 变化生成 revision 事件。

验收：fake provider 捕获的 HTTP request 与 event log 逐字段一致；重放任意一步可以得到相同请求。

### Phase 3：批量生产系统（1–2 天）

交付：

- JSONL query loader；
- 并发、分片、rollout count、retry、timeout；
- SQLite 或等价原子 manifest；
- 基于 `sample_id + rollout_id + config_hash` 的断点恢复；
- 每个 worker 独立 runtime/session。

验收：随机终止进程后可恢复；不会重复成功样本；失败样本具有确定状态和错误原因。

### Phase 4：SFT validator 与 exporter（1–2 天）

交付：

- role 顺序校验；
- tool call ID 唯一性与配对校验；
- arguments JSON 校验；
- reasoning、终止状态、截断、fallback、context revision 校验；
- step/episode/rejected 三类输出。

验收：手工构造的损坏轨迹全部被拒绝；golden trajectories 导出结果通过 chat template 和 loss-mask 检查。

### Phase 5：Benchmark adapters（1–2 天）

交付：

- BrowseComp loader/judge；
- DeepSearchQA loader/judge；
- WideSearch loader/judge；
- 统一结果报告；
- benchmark 与 production runtime-config equality check。

验收：同一个 query 分别经过 production loader 和 benchmark loader 后，进入 runtime 的有效输入、工具、prompt 和预算完全一致。

### Phase 6：兼容性与稳定性验证（2–3 天）

交付：

- OpenAI、vLLM、SGLang 兼容矩阵；
- DeepSeek/Qwen reasoning 字段测试；
- parallel tool calls 测试；
- 1,000 条规模 soak test；
- 性能、失败率、恢复率和拒绝原因统计。

验收：零无配对 tool IDs；零未记录 API call；进程异常后无已完成数据丢失；SFT validator 通过率和拒绝原因可解释。

## 8. 必须建立的测试门禁

1. **Request fidelity**：provider 实际收到的 request 与日志逐字段相同。
2. **Native FC**：生产数据中不存在 XML/text fallback。
3. **Tool pairing**：每个 assistant tool call 都有且只有一个对应 tool message。
4. **Reasoning preservation**：每轮 reasoning 原样保存，不只保存最后一轮。
5. **Context fidelity**：compaction 后的 SFT 输入只能使用真实 post-compaction context。
6. **Runtime identity**：production 和 benchmark 的 runtime/config hash 相同。
7. **Crash recovery**：强制终止后恢复不会漏写、重复或把半成品标记成功。
8. **Template/loss mask**：目标训练框架渲染后，监督区间符合预期。

## 9. 实施优先级

### P0：不满足就不能生产数据

- 唯一 `run_episode()`；
- native-FC-only；
- exact request/response event log；
- reasoning/tool calls/tool IDs 完整保存；
- context revision；
- validator。

### P1：可以规模化生产

- batch、分片、retry、timeout、manifest、resume；
- step SFT exporter；
- 运行统计与拒绝原因。

### P2：完成生产与评测闭环

- 三类 benchmark adapters；
- episode exporter；
- provider 兼容矩阵；
- soak test。

## 10. 时间估算

- 最小可用版本：约 4–7 个工程日；
- 包含完整 validator、三个 benchmark 和恢复机制：约 8–12 个工程日；
- 加上多 provider 验证和规模 soak test：约 2–3 周达到稳定生产状态。

时间不包含外部搜索 API 不稳定、数据清洗和模型训练本身。

## 11. 建议的第一批实施任务

第一批只做 P0，不先接真实 benchmark：

1. 锁定 ResearchHarness commit；
2. 定义 schema 与三条 golden trajectories；
3. 封装唯一 `run_episode()`；
4. 建立 fake OpenAI-compatible provider；
5. 完成 exact trace 与 native-FC 门禁；
6. 完成最小 validator；
7. 用 10 条查询跑通并导出 `sft_step.jsonl`。

通过 P0 验收后再做批量并发和 benchmark，可以避免在不可靠轨迹格式上继续堆功能。

