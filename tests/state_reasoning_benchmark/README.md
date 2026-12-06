# 根目录世界状态 Benchmark

本目录对应根目录 `main.py`，不使用 `track_2b`。

- 完整协议：[STATE_REASONING_BENCHMARK.md](../../docs/STATE_REASONING_BENCHMARK.md)
- Windows 离线结果：[STATE_REASONING_BENCHMARK_RESULTS.md](../../docs/STATE_REASONING_BENCHMARK_RESULTS.md)
- 原始报告：`results/audit_initial_windows.json`、`results/audit_archive_pressure.json`
- 汇总与源码指纹：`results/verification_windows.json`

从项目根目录执行：

```powershell
python -m unittest discover -s tests/state_reasoning_benchmark -p test_benchmark.py -v
python tests/state_reasoning_benchmark/run.py --mode audit
python tests/state_reasoning_benchmark/run.py --mode live --split dev --plan
```

`audit` 禁止联网，提供正确提案回放生产逻辑，不测模型质量。`--plan` 只估计规模。真正的 `live` 必须指定 `--max-remote-calls`，使用当前项目模型配置，可能产生费用；本次没有运行 live。
