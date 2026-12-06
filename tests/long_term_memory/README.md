# 中文主目录：长程记忆 RAG 对照

对同一份合成历史、同一模型、同一问题与提示词，分别提供和移除生产检索上下文。
使用根目录中文实现的 `memory_service._l1_append`、`_l1_evict_to_l3`、`agent.build_system_context`、`knowledge.retrieve` 和 `providers.generation.generate`。
不改应用代码或正在使用的存档。

## 按顺序复用

在项目根目录运行：

```powershell
python tests/state_consistency/run.py
python tests/long_term_memory/test_scoring.py
python tests/long_term_memory/run.py
python tests/long_term_memory/run.py --live
```

- `test_scoring.py`：7 项评分契约测试，不调用模型。
- 默认运行：验证归档、上下文一致性和证据覆盖；没有模型回答，因此准确率明确为 `null`。
- `--live`：使用现有 `.env` / 环境变量中的生成模型连接，预检后发出 60 次真实回答请求。只发送本目录合成数据。
- `--repeats 3`：重复配对实验，共 180 次回答；不支持模型 seed 的服务不能保证温度为零时完全确定。
- `--seed 20261106`：控制题目顺序；每轮两组的先后顺序各占 15 题。
- `--output 路径`：指定报告位置，避免覆盖前一次结果。

默认输出为 `results/context_only.json` 和 `results/live.json`。真实运行每得到一个回答即保存报告，断线或中断后已有结果仍可查看。
服务不可用返回退出码 2，并标记 blocked/incomplete；不会切换成假模型生成准确率。
结果 `status=complete` 表示全部请求已执行，不表示答案全部正确。

## 数据和对照约定

`cases.json` 固定 30 道题：地点、人物、精确事实、事实更新各 6 道，共 24 道有答案题；另外 6 道题询问未记录事实。
更新题先写入旧事实，后写入明确更新。题面不包含标准答案，标准答案仅进入评分器。

历史共 114 轮；事实记录之后追加 60 轮无关记录。保留最新 10 轮工作记忆，104 轮经真实归档函数进入长期记忆。
为隔离 RAG 效果，归档阶段固定触发系统已有的原文回退路径；两组均不调用摘要模型，session summary 为空。
这测量的是事实离开短期窗口后的检索收益，不是摘要压缩质量或完整自然会话记忆系统的端到端成绩。

- **RAG on**：真实 `knowledge.retrieve`，使用现有关键词检索路径。
- **RAG off**：仅在测试进程内让 `knowledge.retrieve` 返回空 `ContextBundle`。
- 两组均保留同样的世界观、角色、短期记忆、实体和空间上下文；脚本逐题断言其他七个上下文分量相同。
- 两组均关闭 embedding 和 reranker，避免把外部检索服务可用性混入这次对照。不能据此评估向量召回或重排收益。
- 全部为 GM 范围的合成历史；不覆盖队伍权限泄漏、真实聊天数据或完整叙事生成入口。问答使用生产上下文构建器加独立事实问答提示词。

## 指标与复核

主指标 `historical_accuracy`：24 道有答案题中严格正确的比例。
模型必须返回仅含字符串 `answer` 的 JSON 对象；答案经 Unicode NFKC、大小写、空白和末尾句号规范化后，必须精确匹配预先登记的答案。
不会因为检索来源命中、答案子串出现或另一个模型“认为正确”就算通过。

未记录题单列 `unanswerable_accuracy`，必须输出 `{"answer":"UNKNOWN"}`。
`format_accuracy` 单列格式成功率。未知题的失败需要检查 `raw_answer`，不能直接认定为幻觉。
`all_planned_historical_accuracy` 将请求失败也计入分母；配对差值只计算两组都有实际输出的题，另报完整配对数。

JSON 保存每道题的原始回答、分数、耗时、提示词哈希、检索证据与来源、数据集哈希、源码和评测脚本指纹。
`retrieval_gold_coverage` 是上下文证据覆盖率，不能当作回答准确率。
只有 24 道有答案题，结果用于回归比较，不能外推为实际使用中的总体准确率。

`results/pilot_prompt_v1.json` 保留首轮实验：初版提示词同时说“回答 UNKNOWN”和“输出 JSON”，模型在未知题输出裸文本 UNKNOWN，被严格格式评分拒绝。
最终版将未知回答明确规定为 JSON，再完整复测；没有放宽评分器或补录回答。

根目录现有 `.gitignore` 忽略 `tests/`。文件已在本地保存，本任务没有修改忽略规则或暂存文件。
