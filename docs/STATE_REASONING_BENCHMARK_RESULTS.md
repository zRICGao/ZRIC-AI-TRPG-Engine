# 根目录主版本：Benchmark 离线验证结果

日期：2026-11-26。生产源码未修改；本次无真实模型调用。

**结论：隔离运行器已接入根目录 main，离线逻辑、状态提交、查询和百科投影检查通过。较大干扰档案下，正确状态提供的查询路径改善了原文证据覆盖；尚未测量真实模型解析质量、QA 正确率或模型费用。**

## 已完成验证

| 项目 | 结果 |
|---|---|
| 基准计分器/隔离边界自测 | 21/21 |
| 主程序状态核心/API 测试 | 39/39 |
| 独立数据库构建 | 84 |
| 生成的上下文 | 464 |
| 离线契约检查 | 270/270 |
| 两组原始输入、共同 RAG 结果 | 一致 |
| SQLite 完整性、源码摘要 | 通过 / 未改变 |
| 上下文越权泄漏 | 本套夹具中 0 |
| 真实模型调用 / QA 准确率 | 0 / 未测量 |

270 项是同一批场景在不同规模上的重复检查，不是 270 个独立场景。

## 原文证据覆盖与实际上下文长度

每个单元有 29 个问题，其中 20 个有 gold 原文证据。覆盖率以这 20 个问题为分母；未知题不计入该分母。平均字符数覆盖全部 29 题。

| 干扰档案 | 最大字符预算 | 文本 RAG 覆盖 | 新架构覆盖 | 文本实际字符均值 | 新架构实际字符均值 |
|---:|---:|---:|---:|---:|---:|
| 8 | 2400 | 100% | 100% | 1332.6 | 2076.8 |
| 8 | 6000 | 100% | 100% | 1332.6 | 2564.6 |
| 64 | 2400 | 80% | 100% | 2334.6 | 2346.3 |
| 64 | 6000 | 85% | 100% | 5919.7 | 5930.9 |
| 64 | 12000 | 100% | 100% | 9652.4 | 10819.3 |
| 256 | 2400 | 80% | 100% | 2347.0 | 2352.8 |
| 256 | 6000 | 80% | 100% | 5911.1 | 5943.7 |
| 256 | 12000 | 85% | 100% | 11923.9 | 11926.6 |

小档案下两组均能找到全部证据，新架构增加结构化信息后反而更长；因此不能笼统宣称缩减输入。在 64 条档案下，正确状态使 2400 字符读出覆盖全部 gold 证据，而文本 RAG 在测试的 12000 字符档才达到相同覆盖。该结果只是 oracle 条件下的读出证据，不是已经证明真实模型能以五分之一上下文保持答案质量。

## 主程序与测试代码问题的区分

旧 Windows 草稿的一项自测留下 SQLite 连接句柄，导致临时目录清理失败。采用已发布 v1 中的显式关闭逻辑后，21 项自测通过。

已有主程序测试最初在导入阶段尝试初始化 embedding 客户端，因环境 SOCKS 代理缺少 socksio 而失败。测试进程设置 EMBEDDING_ENABLED=false、RERANK_ENABLED=false 后，39 项通过；没有安装依赖或改变代理、生产配置、生产代码。

主程序 API 使用既有 tmp/run_offline_tests.py 轮询事件循环执行同一 ASGI 应用，适配受限 Windows socketpair 环境。没有更换被测业务实现。

## 可复现命令

在项目根目录执行：

```powershell
python -m unittest discover -s tests/state_reasoning_benchmark -p test_benchmark.py -v
python tests/state_reasoning_benchmark/run.py --mode audit --output tests/state_reasoning_benchmark/results/audit_replay.json
python tests/state_reasoning_benchmark/run.py --mode audit --gaps 64 256 --budgets 2400 6000 12000 --output tests/state_reasoning_benchmark/results/archive_replay.json
$env:EMBEDDING_ENABLED='false'
$env:RERANK_ENABLED='false'
python tmp/run_offline_tests.py test_state_reasoning test_state_reasoning_api
```

## 原始记录

结果位于 tests/state_reasoning_benchmark/results/：audit_initial_windows.json、audit_archive_pressure.json、verification_windows.json。每份报告保存当次源码、fixture、harness 摘要，全部计划行、提案、状态、来源、规则和百科投影。

未运行真实模型；读出/解析准确率、真实 token、时延收益和费用仍待受调用上限约束的 live 实验。
