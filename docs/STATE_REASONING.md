# 世界状态解释、查询与规则

本实现接入项目根目录 `main.py` 使用的模块。`track_2b/` 保持独立，本次没有同步修改该目录。

这一阶段交付可执行架构，不设置长程召回或一致性评分的通过阈值。离线测试验证协议、事务和集成行为；真实模型的解析质量、长篇片段召回收益、上下文节省和实际费用仍需另外测量。

## 职责与边界

| 部件 | 职责 |
| --- | --- |
| 生成模型 | 解析自然语言；提出专有字段、事实/认知记录、局部转移规则；查询缺失状态；根据反馈修订提案 |
| JEV/既有决策提供方 | 判断原文与提案是否相符、规则是否有依据、行为是否实际产生效果，以及语义条件是否成立 |
| 程序 | 检查引用、类型、证据引文和版本；计算布尔条件及数值变更；执行原子提交 |
| 既有检索与百科 | 保留原始文本，检索结构化记录及其证据，展示规则和历史 |

状态名称和领域因果关系由模型提出。程序预定义的是表达式、操作和一致性约束，不内置“钥匙才能开门”等具体剧情规则。模型可以提出工具替代、例外或局部规则修订，但修订必须带证据和预期规则版本，再接受判定。

目前新解释器只写入 `entity_states` 的专有状态。HP/SAN、背包、地图移动、人物创建仍由现有分支效果路径处理，其最终选定结果是本次解析的约束。重复解析出的同一选定事实保留该路径的可见性与过期设置。

## 执行关系

```mermaid
flowchart TD
    T[原始叙事与所选结果] --> P[模型状态提案]
    P --> Q[状态与历史查询]
    Q --> P
    P --> L[程序条件计算]
    P --> J[JEV 语义判定]
    L --> C[提交前核对]
    J --> C
    C -->|有冲突或未知| P
    C -->|已确认且版本匹配| W[原子写入与百科投影]
```

图中的回路有轮数上限。解析和决策调用都在本解释器的数据库写入事务之外完成；提交前重新检查世界版本、存档 epoch、文本绑定与证据版本。既有触发器自身的 AI 行为仍沿用原来的执行方式。

生成分支：先扩写正文，再解释正文；扩写只保存候选及判定记录。确认分支时才把正文事件、既有效果、通过判定的专有状态与规则一起提交。失败回滚整个提交。未完成解析的正文保存在候选中，返回修订提示。

预设场景：提交前解释非空正文，再核对版本并提交。重复 operation key 不重复写入。聊天及其他待索引事件可在后台解析成历史记录；已在同步路径解释的事件会标记为完成，避免再次解析。

判定记录生命周期为 `needs_review → ready → committed`；修订可覆盖同一操作的未提交结果，读档会使未提交记录变成 `stale`。后台任务为 `pending → running → done/failed`；普通失败需要显式重试，前台抢占则在有限次数内重新排队。

## 数据与语义

新增模块：

- `state_protocol.py`：生成提案的类型协议。
- `state_query.py`：当前状态、历史查询、相关上下文投影。
- `state_rules.py`：三值条件、规则引用、顺序效果计算。
- `state_evidence.py`：原文解析、引文版本验证、提交后证据绑定。
- `state_reasoning.py`：模型解析、查询反馈、决策、缓存、提交及后台任务。
- `state_store.py`：规则修订、观察记录、判定记录、任务表及百科投影。
- `state_api.py`：本机 DM 的查询与管理接口。

新表为 `state_rules`、`state_observations`、`state_reasoning_runs`、`state_reasoning_jobs`。沿用 SQLite 和既有模型服务，不增加外部数据库或依赖包。

`fact` 可以成为当前状态；`belief`、`claim`、`commitment`、`hypothesis` 记录认知、说法、承诺和假设，不能直接覆盖世界事实。`holder_uid` 可指明说话人或认知者。记录保留原文 source ID、原文版本、逐字引文及偏移、事件、作用回合、条件依赖、规则版本和判定结果。

缺失、过期、撤销或不可见信息为 `unknown`，逻辑输出用 JSON `null` 表示。`NOT unknown` 仍为 unknown。`AND` 遇到 false 为 false，否则含 unknown 时为 unknown；`OR` 遇到 true 为 true，否则含 unknown 时为 unknown。语义叶节点由决策提供方处理，未确认时也保留 unknown。

`set`、`remove`、`add` 可组合；先按观察顺序计算临时状态，再按提案中的规则顺序执行。数值加法需要已知的数值状态，可接在本轮较早的赋值之后。类型错误、循环规则引用和最终结果与选定效果相反会进入修订流程。

规则默认 `lifetime: "turn"`，仅本轮使用。`persistent` 规则在当前状态提交路径中登记，之后由模型用 `use_rules` 选择。规则 key 在存档内全局唯一，适合按对象/情境命名；修订带 `expected_revision`。这不是持续自动推导的固定点引擎：过去已发生的效果不会因为条件后来改变而自动撤销。

既有触发器可引用纯程序可判定的规则条件：`{"type":"state_rule","value":{"key":"规则键"}}`。其中尚需语义判定的条件返回未知，不会在这个新叶节点里追加模型调用。

历史索引默认不改当前状态、不启用持久规则。解释历史时不借用今天的状态作为过去的前提；本轮原文中的观察可作为局部前提。本版本没有完整的任意时间点状态重建。将历史资料作为当前状态依据，需要显式 `current_write: true`，再走提交接口。

## 模型提案示例

下面是格式示例，实体 ID 和引文必须来自实际输入。规则表达的因果关系仍需模型和 JEV 根据上下文判断。

```json
{
  "definitions": [
    {"key":"wet","display_name":"湿润","description":"是否湿润","value_type":"boolean"},
    {"key":"ignitable","display_name":"可点燃","description":"是否可点燃","value_type":"boolean"}
  ],
  "observations": [{
    "id":"rain","kind":"fact",
    "effect":{"entity_uid":"ent_torch","state_key":"wet","value":true},
    "evidence":[{"source_id":"candidate:42","quote":"火把在雨中湿透了，已经无法点燃。"}]
  }],
  "rules": [{
    "key":"ent_torch_rain_effect","description":"这支火把受本轮雨水影响无法点燃",
    "lifetime":"turn",
    "condition":{"op":"and","args":[
      {"op":"eq","query":{"entity_uid":"ent_torch","state_key":"wet"},"value":true},
      {"op":"semantic","id":"rain_damage","question":"本轮雨水是否足以使这支火把无法点燃？"}
    ]},
    "effects":[{"entity_uid":"ent_torch","state_key":"ignitable","value":false}],
    "evidence":[{"source_id":"candidate:42","quote":"火把在雨中湿透了，已经无法点燃。"}]
  }]
}
```

模型可先返回 `queries: [{"entity_uid":"ent_torch","state_key":"wet"}]`。程序返回状态、历史和可验证原文，再在预算内请求最终提案。模型不能把看不到的字段默认为 false。

## API

这些接口沿用本机 DM 访问限制，不向手机/远端客户端开放原始判定证据。

| 方法与路径 | 作用 |
| --- | --- |
| `POST /api/world/reasoning/query` | 查询状态/历史或计算表达式；不调用模型 |
| `POST /api/world/reasoning/analyze` | 解释一个 `event_id` 或一个百科原始 `source_key`，两者选一 |
| `POST /api/world/reasoning/commit` | 按 run ID、操作键和预期世界 token 提交 |
| `GET /api/world/reasoning/runs/{run_id}` | 原始来源、提案、依赖、决策、预算记录与状态 |
| `GET /api/world/reasoning/rules` | 有效的最新规则；支持 `viewer`、`timeline_id` |
| `POST /api/world/reasoning/index` | 对指定历史事件排队或重试失败任务 |
| `GET /api/world/reasoning/jobs` | 最近 200 条任务及错误状态 |

查询请求：

```json
{"query":{"entity_uid":"ent_torch","state_key":"wet"},"timeline_id":1}
```

解析请求示例：

```json
{"source_key":"document/12","operation_key":"document-12-review-1","current_write":false}
```

解析返回 `ready` 后，可提交为历史记录：

```json
{"run_id":"reason_...","operation_key":"document-12-commit-1","expected_token":"解析返回的 state_token"}
```

`current_write` 在分析阶段确定，提交接口不能临时把历史索引升级为当前事实。相同输入可复用 ready 判定；改变输入需要新操作键。世界变化、证据失效或读档之后，旧判定不能覆盖新世界。

## 检索、百科与存档

相关状态值、规则和实体索引送入解释模型；不相关状态值省略并标明省略数量，模型仍可查询。普通推演上下文增加最多 6000 字符的相关结构化历史与规则。原始文本、既有向量检索和 reranker 保留；本阶段没有宣称整条生成链路的总上下文一定减少。

结构化历史和持久规则进入既有百科来源/证据流程。它们携带原文引用，不能把原文、摘要和结构化副本当作多个独立证据。原文被修改、删除、停用或事件被撤销时，依赖它们的结构化记录与规则停止参与查询和投影；最新规则失效不会自动复活旧修订。

当前状态与历史记录分开维护。撤销来源事件后其状态不可见，但不会猜测或自动恢复更早状态。编辑资料导致规则失效，也不会擅自撤销已提交过的世界结果；更正当前状态需要新提交或既有回档功能。

本版本自动产生的解释记录采用 GM 可见性，并保留队伍范围。队伍上下文不会借用另一队伍的状态和规则。新表随快照保存；旧存档缺少这些表时清空对应数据，避免继承另一个世界的状态索引。读档恢复已提交记录，并使未提交判定失效。

## 开关与成本边界

配置在根目录 `.env.example` 中列出；运行时读取相同名称的环境变量。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `STATE_REASONING_ENABLED` | `true` | 启用自动分支/场景解析及后台索引 |
| `STATE_REASONING_ROUNDS` | `2` | 单次解释轮数，程序限制为 1–4 |
| `STATE_REASONING_MAX_TOKENS` | `4500` | 每次解析生成的输出 token 上限 |
| `STATE_REASONING_MAX_INPUT_CHARS` | `80000` | 本层可见输入字符预算；超出时返回待修订 |
| `STATE_REASONING_MAX_QUESTIONS` | `24` | 每轮最多的判定问题，限制为 1–96 |
| `STATE_REASONING_DECISION_BATCH_SIZE` | `8` | 每批判定问题数，限制为 1–16 |
| `STATE_REASONING_JOB_ATTEMPTS` | `3` | 后台任务因前台抢占而再次尝试的累计上限，限制为 1–5 |
| `WIKI_AUTO_SYNTHESIS` | `true` | 既有后台 worker 开关；关闭时后台状态索引也不运行 |

解析复用主生成服务，判定复用 `DECISION_PROVIDER` 及既有回退链。典型小提案是一轮解析加一批判定；查询、修订和提供方回退会增加调用。默认问题/批次预算下，每轮最多三次决策批次，批次内部仍受已有提供方超时与回退设置影响。这是工作量边界，不是货币费用保证。

审计记录包括输入字符数、实际是否请求解析模型、耗时、决策批次和提供方阶段；底层字符串生成接口没有提供 usage，本层不虚构 token 或费用。超过输入预算的长文需要缩小或拆分资料，本版本未做自动长文分块解析。普通失败与达到抢占重试上限的任务记录错误，显式重试后才继续。

`STATE_REASONING_ENABLED=false` 可切回既有自动生成/提交流程。已保存记录的查询和显式管理 API 仍可使用；该开关不删除存档。

## 验证方式与剩余工作

离线测试使用临时数据库和替身模型。核心用例覆盖动态定义与规则、语义和布尔条件结合、未知值、历史/当前隔离、规则版本、原文修订失效、同队伍与跨队伍读取、顺序数值效果、预算、超时、并发返回、幂等、回滚、读档、候选扩写、真实提交入口以及 API 权限。

```powershell
python -m unittest discover -s tests -p test_state_reasoning.py
python -m unittest discover -s tests -p test_state_reasoning_api.py
```

本次受限 Windows 环境中，标准 TestClient 的事件循环阻塞在本机 socketpair 初始化。API 和原有回归测试使用临时 `tmp/run_offline_tests.py`，在不打开网络端口的轮询事件循环上运行相同的 ASGI 应用；没有修改生产事件循环。

本次结果：新增核心与 API 测试 39 项通过；世界状态、百科、聊天归档、互动、推演、决策、正文处理和运行配置相关回归共 192 项通过。修改的 Python 模块通过语法编译检查。没有进行真实模型长剧情实验，也没有把这些测试数量当作记忆提升的证据。

当前仓库的 `.gitignore` 排除了大部分根目录源码、测试与文档。本次修改保存在根目录主版本；没有强制添加文件、修改忽略规则或提交 Git，因此普通 `git diff` 不会列出全部本地代码改动。

下一阶段需要真实模型与长剧情回放，测量提案正确性、原文片段召回、叙事/状态矛盾、延迟和账单用量。模型之间可能产生相关误判；类型有效和引文存在不能证明因果解释正确。本阶段尚未增加前端规则编辑器、任意时间点重建或自动反向撤销推导。
